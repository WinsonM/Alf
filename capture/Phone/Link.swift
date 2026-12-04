import CryptoKit
import Foundation
import Observation
import Security

/// 和 Mac 的配对：Mac 在哪（主机名、端口）、它的证书指纹、交录音用的口令。
/// 口令放钥匙串，其余放 UserDefaults。
@Observable
final class Link {
    private(set) var host: String?
    private(set) var port = Wire.defaultPort
    private(set) var pin: String?
    private(set) var paired = false

    private static let account = "alf-intake-token"
    private let defaults = UserDefaults.standard

    init() {
        host = defaults.string(forKey: "host")
        pin = defaults.string(forKey: "pin")
        if defaults.integer(forKey: "port") > 0 { port = defaults.integer(forKey: "port") }
        paired = host != nil && pin != nil && token != nil
    }

    var token: String? { Self.readToken() }

    private static func readToken() -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var out: AnyObject?
        guard SecItemCopyMatching(query as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static func makeBaseURL(host: String, port: Int) -> URL? {
        var parts = URLComponents()
        parts.scheme = "https"
        parts.host = host
        parts.port = port
        return parts.url
    }

    /// 记下这次配对。口令存不进钥匙串就不算配上（返回 false）。
    func save(host: String, port: Int, pin: String, token: String) -> Bool {
        forgetToken()
        let item: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrAccount as String: Self.account,
            kSecValueData as String: Data(token.utf8),
            kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
        ]
        guard SecItemAdd(item as CFDictionary, nil) == errSecSuccess else { return false }
        defaults.set(host, forKey: "host")
        defaults.set(port, forKey: "port")
        defaults.set(pin, forKey: "pin")
        self.host = host
        self.port = port
        self.pin = pin
        paired = true
        return true
    }

    func forget() {
        forgetToken()
        for key in ["host", "port", "pin"] { defaults.removeObject(forKey: key) }
        host = nil
        pin = nil
        port = Wire.defaultPort
        paired = false
    }

    private func forgetToken() {
        SecItemDelete([kSecClass as String: kSecClassGenericPassword, kSecAttrAccount as String: Self.account] as CFDictionary)
    }

    /// 从钥匙串和 UserDefaults 读取当前配对信息（可在后台回调线程安全调用）。
    static func stored() -> (base: URL, token: String, pin: String)? {
        let defaults = UserDefaults.standard
        guard let host = defaults.string(forKey: "host"),
              let pin = defaults.string(forKey: "pin"),
              let token = readToken() else { return nil }
        let port = defaults.integer(forKey: "port") > 0 ? defaults.integer(forKey: "port") : Wire.defaultPort
        guard let base = makeBaseURL(host: host, port: port) else { return nil }
        return (base, token, pin)
    }

    /// 给人核对用的短码（指纹头八位分两组）。
    static func checkCode(_ pin: String) -> String {
        let head = pin.prefix(8).uppercased()
        return "\(head.prefix(4))-\(head.suffix(4))"
    }
}

/// 只认配对时记下的那一张自签证书。
final class PinnedSession: NSObject, URLSessionDelegate {
    private let expected: String?
    private(set) var seen: String?
    private(set) lazy var session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 20
        config.timeoutIntervalForResource = 120
        config.waitsForConnectivity = false
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    init(expected: String?) { self.expected = expected }

    static func leafTrust(from challenge: URLAuthenticationChallenge) -> (SecTrust, String)? {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let trust = challenge.protectionSpace.serverTrust,
              let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate],
              let leaf = chain.first else {
            return nil
        }
        let fingerprint = SHA256.hash(data: SecCertificateCopyData(leaf) as Data).map { String(format: "%02x", $0) }.joined()
        return (trust, fingerprint)
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge) async
        -> (URLSession.AuthChallengeDisposition, URLCredential?) {
        guard let (trust, print) = Self.leafTrust(from: challenge) else {
            return (.cancelAuthenticationChallenge, nil)
        }
        seen = print
        if let expected, expected != print { return (.cancelAuthenticationChallenge, nil) }
        return (.useCredential, URLCredential(trust: trust))
    }
}
