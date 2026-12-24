import MossForgeCore
import MossForgeEngine
import SwiftUI
import Tweakbench

/// Merge → Test Images → Turbo mix: which Turbo LoRAs, how strong, and the sampler settings to run them with.
struct TurboMixEditor: View {
    @Environment(AppStore.self) private var store
    @Binding var mix: TurboMix

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(mix.loras.indices, id: \.self) { i in row(i) }
            HStack(spacing: 14) {
                Menu("Add LoRA") {
                    let free = store.library.loras.filter { item in !mix.loras.contains { $0.url.standardizedFileURL == item.url.standardizedFileURL } }
                    let turbos = free.filter(Self.isTurbo)
                    Section("Turbo") { ForEach(turbos) { add($0) } }
                    Section("Other") { ForEach(free.filter { !Self.isTurbo($0) }) { add($0) } }
                }
                .fixedSize().tweakable("merge.tests.mix.add")
                Spacer()
                Picker("Sampler", selection: $mix.ancestral) {
                    Text("Euler").tag(false)
                    Text("Euler a").tag(true)
                }
                .fixedSize().help("Euler a adds a little fresh noise at each step").tweakable("merge.tests.mix.sampler")
                Picker("Scheduler", selection: $mix.schedule) {
                    ForEach(MossScheduleKind.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .fixedSize()
                .help("Simple spreads every step evenly. MOSS keeps the last step for a small clean-up.")
                .tweakable("merge.tests.mix.scheduler")
                Stepper("\(mix.steps) steps", value: $mix.steps, in: 1...30).fixedSize().monospacedDigit()
                    .tweakable("merge.tests.mix.steps")
            }
            if !mix.isUsable {
                Text("Add at least one Turbo LoRA. Without one, this few steps only gives a blur.").font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
    }

    /// Known few-step recipes, plus anything whose folder or name says so (makers' own Turbos have no recipe file).
    private static func isTurbo(_ item: ModelItem) -> Bool {
        item.isDistill || ["turbo", "dmd", "distill"].contains { item.relativePath.lowercased().contains($0) }
    }

    private func add(_ item: ModelItem) -> some View {
        Button(item.name) { mix.loras.append(LoRASpec(url: item.url, strength: mix.loras.isEmpty ? item.sidecar.strength ?? 1 : 0.25)) }
    }

    private func row(_ i: Int) -> some View {
        // The row can be redrawn once more after its LoRA is removed.
        let lora = mix.loras.indices.contains(i) ? mix.loras[i] : LoRASpec(url: URL(fileURLWithPath: "/"))
        let name = lora.url.deletingPathExtension().lastPathComponent
        let strength = Binding(
            get: { mix.loras.indices.contains(i) ? mix.loras[i].strength : 0 },
            set: { if mix.loras.indices.contains(i) { mix.loras[i].strength = (min(2, max(0, $0)) * 100).rounded() / 100 } })
        return HStack {
            Text(name).font(.callout).lineLimit(1).truncationMode(.middle).help(name).frame(width: 220, alignment: .leading)
            Slider(value: strength, in: 0...1.5).accessibilityLabel("Strength of \(name)")
            TextField("Strength", value: strength, format: .number.precision(.fractionLength(2)))
                .labelsHidden().multilineTextAlignment(.trailing).frame(width: 48)
            Button { mix.loras.remove(at: i) } label: { Image(systemName: "xmark.circle.fill") }
                .buttonStyle(.plain).foregroundStyle(.secondary).help("Remove").accessibilityLabel("Remove \(name)")
        }
    }
}
