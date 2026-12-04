import Foundation

/// 一份很小的流水账：什么时候收到了文件、排了几个上传、每个上传是成了还是为什么没成。
/// 只记事件和数字，不记任何内容。真机上看不到控制台，出了问题靠它知道卡在哪一步。
enum Diag {
    private static let queue = DispatchQueue(label: "alf.diag")
    private static let file = URL.appFolder("diag").appendingPathComponent("log.txt")
    private static let limit = 64 * 1024
    private static let stamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "MM-dd HH:mm:ss"
        return f
    }()

    static func log(_ line: String) {
        let now = Date()
        queue.async {
            let text = "\(stamp.string(from: now)) \(line)\n"
            guard let data = text.data(using: .utf8) else { return }
            if let size = (try? FileManager.default.attributesOfItem(atPath: file.path))?[.size] as? Int, size > limit,
               let old = try? Data(contentsOf: file) {
                try? old.suffix(limit / 2).write(to: file)        // 太长了：只留后一半
            }
            if let handle = try? FileHandle(forWritingTo: file) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: data)
            } else {
                try? data.write(to: file)
            }
        }
    }
}
