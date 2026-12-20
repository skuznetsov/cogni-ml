import Foundation
import Vision
import ImageIO
import Darwin

struct Line: Codable {
    let text: String
    let confidence: Float
    let box: [Double]
}

struct Sample: Codable {
    let name: String
    let lines: [Line]
}

enum DiagnosticError: Error, CustomStringConvertible {
    case usage
    case image(String)
    case recognition(String)
    var description: String {
        switch self {
        case .usage: return "Usage: qwen_image21_video_ocr image.png [image.png ...]"
        case .image(let path): return "Cannot decode image: \(path)"
        case .recognition(let path): return "Recognition returned no result collection: \(path)"
        }
    }
}

func recognize(_ path: String) throws -> Sample {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw DiagnosticError.image(path)
    }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    request.customWords = []
    request.usesCPUOnly = true
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    guard let observations = request.results else {
        throw DiagnosticError.recognition(path)
    }
    let lines = try observations.map { observation -> Line in
        guard let candidate = observation.topCandidates(1).first else {
            throw DiagnosticError.recognition(path)
        }
        let b = observation.boundingBox
        return Line(text: candidate.string, confidence: candidate.confidence,
                    box: [Double(b.minX), Double(1 - b.maxY), Double(b.width), Double(b.height)])
    }.sorted {
        if $0.box[1] != $1.box[1] { return $0.box[1] < $1.box[1] }
        return $0.box[0] < $1.box[0]
    }
    return Sample(name: url.lastPathComponent, lines: lines)
}

do {
    let paths = Array(CommandLine.arguments.dropFirst())
    guard !paths.isEmpty else { throw DiagnosticError.usage }
    let samples = try paths.map(recognize)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(samples)
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([10]))
} catch {
    FileHandle.standardError.write(Data(("OCR error: \(error)\n").utf8))
    exit(1)
}
