import Foundation

struct BoardState: Decodable {
    let led: String
    let action: String?
    let manual: Bool?
    let classification: String?

    enum CodingKeys: String, CodingKey {
        case led, action, manual
        case classification = "class"
    }
}

enum VoiceKrishiError: LocalizedError {
    case unavailable(String)
    var errorDescription: String? {
        switch self { case .unavailable(let message): return message }
    }
}

struct BoardClient {
    var address: String

    func request(_ path: String, audio: Data? = nil, manual: Bool = false) async throws -> BoardState {
        let parts = address.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4, parts.allSatisfy({ UInt8($0) != nil }),
              let url = URL(string: "http://\(address)\(path)") else {
            throw VoiceKrishiError.unavailable("Enter the controller’s Wi-Fi IP address.")
        }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 4)
        if manual || audio != nil {
            request.httpMethod = "POST"
            request.httpBody = audio ?? Data()
            request.setValue("iPhone", forHTTPHeaderField: "X-VoiceKrishi-Client")
        }
        if audio != nil {
            request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw VoiceKrishiError.unavailable("Controller returned HTTP \(code).")
        }
        let state = try JSONDecoder().decode(BoardState.self, from: data)
        guard ["ON", "OFF"].contains(state.led) else {
            throw VoiceKrishiError.unavailable("Invalid controller state.")
        }
        return state
    }
}
