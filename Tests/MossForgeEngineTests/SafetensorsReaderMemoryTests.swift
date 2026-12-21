import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

/// Reading tensors must not leave their buffers behind: re-attaching LoRAs image after image grew a batch by
/// 1.4 GB each time (2026-12-21), because `FileHandle` autoreleases what it reads and an async run never drains it.
@Suite(.serialized) struct SafetensorsReaderMemoryTests {
    @Test("reading a tensor many times keeps the footprint level")
    func readsAreFreed() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("reader-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let size = 32 << 20
        let header = Data(#"{"t":{"dtype":"U8","shape":[\#(size)],"data_offsets":[0,\#(size)]}}"#.utf8)
        var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        file.append(header)
        file.append(Data(repeating: 7, count: size))
        try file.write(to: url)
        file = Data()

        let reader = try SafetensorsReader(url: url)
        defer { reader.close() }
        let before = TrainingLog.processFootprint()
        var sum = 0
        for _ in 0..<24 { sum += Int(try reader.bytes("t")[size - 1]) }
        let grown = TrainingLog.processFootprint() - before
        #expect(sum == 24 * 7)
        #expect(grown < 200 << 20, "grew \(grown >> 20) MB over 24 reads of 32 MB")
    }
}
