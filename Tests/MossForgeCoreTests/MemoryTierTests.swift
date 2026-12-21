import Foundation
import Testing

@testable import MossForgeCore

@Suite struct MemoryTierTests {
    let gib: UInt64 = 1 << 30

    @Test func sixtyFourGBAndUpIsRecommended() {
        // A 64 GB Mac reports exactly 64 GiB of physical memory.
        #expect(MossMemoryTier(physicalMemory: 64 * gib) == .recommended)
        #expect(MossMemoryTier(physicalMemory: 192 * gib) == .recommended)
        #expect(MossMemoryTier(physicalMemory: 64 * gib).notice == nil)
        #expect(MossMemoryTier(physicalMemory: 64 * gib).defaultResidencyMode == .auto)
    }

    @Test func thirtyTwoToSixtyFourGBIsLimitedAndSavesMemory() {
        for size: UInt64 in [32, 36, 48] {
            let tier = MossMemoryTier(physicalMemory: size * gib)
            #expect(tier == .limited)
            #expect(tier.defaultResidencyMode == .saveMemory)
            #expect(tier.notice?.contains("64 GB") == true)
            #expect(tier.notice?.contains("Save memory") == true)
        }
    }

    @Test func underThirtyTwoGBIsBelowTheMinimum() {
        for size: UInt64 in [8, 16, 24] {
            let tier = MossMemoryTier(physicalMemory: size * gib)
            #expect(tier == .belowMinimum)
            #expect(tier.defaultResidencyMode == .saveMemory)
            #expect(tier.notice?.contains("32 GB") == true)
        }
    }

    @Test func noticeNamesThisMacsMemory() {
        #expect(MossMemoryTier.notice(physicalMemory: 36 * gib)?.contains("36 GB") == true)
        #expect(MossMemoryTier.notice(physicalMemory: 16 * gib)?.contains("16 GB") == true)
        #expect(MossMemoryTier.notice(physicalMemory: 128 * gib) == nil)
    }
}

/// MLX keeps freed buffers up to most of RAM unless told otherwise; a run of edits at mixed sizes filled a 192 GB Mac.
@Suite struct MossCacheLimitTests {
    static let gb: UInt64 = 1 << 30

    @Test("the buffer cache is capped, tighter on small Macs", arguments: [(192, 4), (64, 4), (48, 2), (32, 2), (16, 1)] as [(UInt64, Int)])
    func byMemory(memory: UInt64, limit: Int) {
        #expect(MossMemoryTier.cacheLimit(physicalMemory: memory * Self.gb, override: nil) == limit << 30)
    }

    @Test("an override in GB is for measurements; nonsense is ignored")
    func override() {
        #expect(MossMemoryTier.cacheLimit(physicalMemory: 192 * Self.gb, override: "0.5") == 1 << 29)
        for bad in ["", "lots", "-1", "nan", "inf"] {
            #expect(MossMemoryTier.cacheLimit(physicalMemory: 192 * Self.gb, override: bad) == 4 << 30)
        }
    }
}
