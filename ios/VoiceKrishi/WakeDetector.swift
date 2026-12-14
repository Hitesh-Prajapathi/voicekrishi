import CoreML
import Foundation

final class WakeDetector {
    private struct Config: Decodable {
        let mean: Float
        let std: Float
        let input_scale: Float
        let input_zero_point: Int32
    }
    private let config: Config
    private let model: MLModel

    init() throws {
        guard let modelURL = Bundle.main.url(forResource: "Wake", withExtension: "mlmodelc"),
              let configURL = Bundle.main.url(forResource: "WakeConfig", withExtension: "json") else {
            throw VoiceKrishiError.unavailable("The VoiceKrishi wake model is missing.")
        }
        config = try JSONDecoder().decode(Config.self, from: Data(contentsOf: configURL))
        model = try MLModel(contentsOf: modelURL)
    }

    func score(_ utterance: [Int16]) throws -> Double {
        let window = Self.window(utterance, size: 19_200)
        let x = try MLMultiArray(shape: [1, 49, 40], dataType: .float32)
        window.withUnsafeBufferPointer { pcm in
            wakeFeatures(pcm.baseAddress, config.mean, config.std, config.input_scale,
                         config.input_zero_point, x.dataPointer.assumingMemoryBound(to: Float.self))
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["features": MLFeatureValue(multiArray: x)])
        guard let scores = try model.prediction(from: input).featureValue(for: "scores")?.multiArrayValue else {
            throw VoiceKrishiError.unavailable("The wake model returned no scores.")
        }
        return scores[0].doubleValue
    }

    static func window(_ samples: [Int16], size: Int) -> [Int16] {
        if samples.count == size { return samples }
        if samples.count < size {
            let left = (size - samples.count) / 2
            return Array(repeating: 0, count: left) + samples + Array(repeating: 0, count: size - samples.count - left)
        }
        var sums = [Double](repeating: 0, count: samples.count + 1)
        for (i, sample) in samples.enumerated() {
            sums[i + 1] = sums[i] + Double(sample) * Double(sample)
        }
        let best = stride(from: 0, through: samples.count - size, by: 160).max {
            sums[$0+size] - sums[$0] < sums[$1+size] - sums[$1]
        } ?? 0
        return Array(samples[best..<best+size])
    }
}
