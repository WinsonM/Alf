import Foundation
import Observation
import UIKit

/// 把"待传"文件夹里的录音交给 Mac。交成了才删。
///
/// 用的是系统的后台传输（background URLSession）：App 只管把"传这个文件"登记给系统，真正传的是系统自己，
/// App 被挂起、被关掉都照传，传完了系统再叫醒 App 来收结果。
/// 第一版是 App 被叫醒时自己动手传——手表每送来一段，系统只给 App 一两秒，一次上传都做不完就又被挂起了，
/// 结果手机在后台时一段也交不出去，全压在手机上。
///
/// Mac 够不着的时候（不在家、Mac 睡了）不反复空试：只留一个文件当"探路的"，隔一阵试一次，间隔逐渐拉长；
/// 探路的成了，剩下的才一起排上。只走 Wi-Fi，不用蜂窝流量。
@Observable
final class Uploader: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    // 界面上看的几样（只在主线程上改）
    private(set) var pending = 0
    private(set) var lastUpload: Date?
    private(set) var problem: String?
    private(set) var busy = false

    static let sessionID = "alf.capture.upload"
    private static let maxInFlight = 200                      // 一次最多登记这么多个，传完再补
    private static let backoff: [TimeInterval] = [60, 120, 300, 600, 900]

    @ObservationIgnored private let link: Link
    @ObservationIgnored private let queue = DispatchQueue(label: "alf.uploader")      // 下面这几样只在这条队列上碰
    @ObservationIgnored private var streak = UserDefaults.standard.integer(forKey: "upload.streak")   // 连着几次够不着 Mac；0 = 通着
    @ObservationIgnored private var probe: String?            // 够不着的时候，探路的那个文件
    @ObservationIgnored private var blocked = false           // Mac 不认这台手机了：等重新配对
    @ObservationIgnored private var wrongCert = false
    /// 系统为了交付后台传输的结果把 App 叫起来时给的回调：结果都处理完要调它。
    @ObservationIgnored var backgroundCompletion: (() -> Void)?

    @ObservationIgnored private lazy var session: URLSession = {
        let config = URLSessionConfiguration.background(withIdentifier: Self.sessionID)
        config.isDiscretionary = false                        // 能传就传，不等系统挑"合适的时候"
        config.sessionSendsLaunchEvents = true
        config.allowsCellularAccess = false                   // Mac 只在家里的 Wi-Fi 上：没有 Wi-Fi 时系统替我们等着
        config.timeoutIntervalForRequest = 30
        config.timeoutIntervalForResource = 3 * 86400
        config.httpMaximumConnectionsPerHost = 2
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    init(link: Link) {
        self.link = link
        super.init()
        _ = session                                           // 接回上次留下的传输：结果会从回调里来
        kick()
    }

    private func files() -> [URL] {
        let all = (try? FileManager.default.contentsOfDirectory(at: Relay.outbox, includingPropertiesForKeys: nil)) ?? []
        return all.filter { $0.pathExtension == "m4a" }.sorted { $0.lastPathComponent < $1.lastPathComponent }      // 文件名以时刻开头：早的先传
    }

    /// 看一眼有没有该登记给系统的文件。哪个线程都能调；手表每送来一段、App 回到前台、后台刷新时都会调。
    func kick() {
        queue.async { self.sync() }
    }

    /// 他点了"现在传"：不等探路的间隔，马上全部重试。
    func retryNow() {
        queue.async {
            self.setStreak(0)
            self.blocked = false
            self.session.getAllTasks { tasks in
                tasks.forEach { $0.cancel() }                 // 取消掉在等间隔的；它们的回调会把文件重新排上
                self.queue.async { self.sync() }
            }
        }
    }

    private func setStreak(_ value: Int) {
        streak = value
        UserDefaults.standard.set(value, forKey: "upload.streak")
        if value == 0 { probe = nil }
    }

    private func sync() {
        guard let stored = Link.stored() else {
            publish(pending: files().count, busy: false, problem: nil)
            return
        }
        session.getAllTasks { tasks in
            self.queue.async {
                let files = self.files()
                let listed = Set(files.map(\.lastPathComponent))
                let inFlight = Set(tasks.filter { $0.state == .running || $0.state == .suspended }.compactMap(\.taskDescription))
                let waiting = files.filter { !inFlight.contains($0.lastPathComponent) }
                if !self.blocked {
                    if self.streak == 0 {
                        for url in waiting.prefix(max(0, Self.maxInFlight - inFlight.count)) { self.enqueue(url, stored, after: nil) }
                        if !waiting.isEmpty { Diag.log("enqueue \(min(waiting.count, max(0, Self.maxInFlight - inFlight.count))) of \(files.count)") }
                    } else if inFlight.isDisjoint(with: listed), let first = files.first {
                        // 够不着 Mac：只留一个探路的，过一阵再试
                        let delay = Self.backoff[min(self.streak, Self.backoff.count) - 1]
                        self.probe = first.lastPathComponent
                        self.enqueue(first, stored, after: delay)
                        Diag.log("probe in \(Int(delay))s, \(files.count) waiting")
                    }
                }
                let trouble: String? = self.blocked ? (self.wrongCert ? "Mac 的证书对不上，可能要重新配对" : "Mac 不认这台手机了，要重新配对")
                    : self.streak > 0 ? "现在够不着 Mac。回到家里的 Wi-Fi 会自己接着传" : nil
                self.publish(pending: files.count, busy: self.streak == 0 && !self.blocked && !files.isEmpty, problem: trouble)
            }
        }
    }

    private func enqueue(_ url: URL, _ stored: (base: URL, token: String, pin: String), after delay: TimeInterval?) {
        let name = url.deletingPathExtension().lastPathComponent.split(separator: "_", maxSplits: 1)
        guard let millis = Double(name.first ?? "") else {
            try? FileManager.default.removeItem(at: url)      // 名字不对的不是我们放的
            return
        }
        var request = URLRequest(url: stored.base.appendingPathComponent("recordings"))
        request.httpMethod = "PUT"
        request.setValue("Bearer \(stored.token)", forHTTPHeaderField: "Authorization")
        request.setValue(String(millis / 1000), forHTTPHeaderField: "X-Started-At")
        request.setValue(name.count > 1 ? String(name[1]) : "watch", forHTTPHeaderField: "X-Device")
        request.setValue("audio/mp4", forHTTPHeaderField: "Content-Type")
        let task = session.uploadTask(with: request, fromFile: url)
        task.taskDescription = url.lastPathComponent          // 回调里靠它知道是哪个文件
        if let delay { task.earliestBeginDate = Date(timeIntervalSinceNow: delay) }
        task.resume()
    }

    private func publish(pending: Int, busy: Bool, problem: String?) {
        DispatchQueue.main.async {
            self.pending = pending
            self.busy = busy
            self.problem = problem
        }
    }

    // MARK: 系统传完一个（或者没传成）

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        queue.async {
            let name = task.taskDescription ?? ""
            let url = Relay.outbox.appendingPathComponent(name)
            let code = (task.response as? HTTPURLResponse)?.statusCode ?? 0
            if error == nil, code == 200 || code == 201 {
                try? FileManager.default.removeItem(at: url)
                if self.streak > 0 { Diag.log("reachable again") }
                self.setStreak(0)
                self.blocked = false
                DispatchQueue.main.async { self.lastUpload = Date() }
                Diag.log("ok \(name)")
            } else if error == nil, code == 413 || code == 422 {
                try? FileManager.default.removeItem(at: url)  // Mac 说这一段它不收（坏文件、太旧）：留着也没用
                Diag.log("refused \(code) \(name)")
            } else if error == nil, code == 401 {
                self.blocked = true
                self.wrongCert = false
                Diag.log("401 \(name)")
            } else if (error as? URLError)?.code == .cancelled {
                if self.wrongCert { self.blocked = true }
                Diag.log("cancelled \(name) wrongCert=\(self.wrongCert)")
            } else {
                // 够不着 Mac（不在家、Mac 睡了、网断了）或者 Mac 那边出了错：进入"探路"的状态
                if self.streak == 0 { self.setStreak(1) } else if name == self.probe { self.setStreak(self.streak + 1) }
                Diag.log("fail \(name) http=\(code) err=\((error as? URLError)?.code.rawValue ?? 0) streak=\(self.streak)")
            }
            self.sync()
        }
    }

    /// 只认配对时记下的那一张证书。
    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard let (trust, seen) = PinnedSession.leafTrust(from: challenge) else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        if seen == Link.stored()?.pin {
            completionHandler(.useCredential, URLCredential(trust: trust))
        } else {
            queue.async { self.wrongCert = true }             // 不是那张证书：有人冒充，或者 Mac 重装过
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        DispatchQueue.main.async {
            self.backgroundCompletion?()
            self.backgroundCompletion = nil
        }
    }

    // MARK: 配对

    /// 拿配对码去换口令。成功返回核对码（给人和 Mac 上显示的对一眼）；失败抛出给人看的原因。
    @MainActor
    func pair(host: String, port: Int, code: String) async throws -> String {
        var parts = URLComponents()
        parts.scheme = "https"
        parts.host = host
        parts.port = port
        parts.path = "/pair"
        guard let url = parts.url else { throw PairError("地址不对") }
        let pinned = PinnedSession(expected: nil)
        defer { pinned.session.finishTasksAndInvalidate() }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["code": code])
        let data: Data, response: URLResponse
        do {
            (data, response) = try await pinned.session.data(for: request)
        } catch {
            throw PairError("连不上这台 Mac。手机和它在同一个 Wi-Fi 上吗？")
        }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        let body = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
        guard status == 200, let token = body["token"] as? String, let seen = pinned.seen else {
            throw PairError(body["detail"] as? String ?? "没配上（\(status)）")
        }
        // Mac 告诉我们它在局域网里的名字（xxx.local）：以后用名字找它，路由器给它换了 IP 也不怕
        guard link.save(host: body["host"] as? String ?? host, port: body["port"] as? Int ?? port, pin: seen, token: token) else {
            throw PairError("口令没能存进这部手机的钥匙串，没配上")
        }
        Diag.log("paired")
        retryNow()
        return Link.checkCode(seen)
    }

    @MainActor
    func unpair() {
        link.forget()
        session.getAllTasks { tasks in tasks.forEach { $0.cancel() } }
        queue.async {
            self.setStreak(0)
            self.blocked = false
            self.sync()
        }
    }
}

struct PairError: LocalizedError {
    let why: String
    init(_ why: String) { self.why = why }
    var errorDescription: String? { why }
}
