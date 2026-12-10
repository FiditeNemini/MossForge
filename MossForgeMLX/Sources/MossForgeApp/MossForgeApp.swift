import SwiftUI
import Tweakbench

/// The MossForge macOS app — composition root. One `AppStore`
/// holds the engine (`MossBackend` when MOSS weights are found, else the canned `StubBackend`) and is
/// shared through the environment to every screen.
@main
struct MossForgeApp: App {
    @State private var store = AppStore()

    init() {
        // Launched via `swift run` there is no bundle: make it a regular foreground app with a menu bar.
        NSApplication.shared.setActivationPolicy(.regular)
        DispatchQueue.main.async { NSApplication.shared.activate(ignoringOtherApps: true) }
    }

    var body: some Scene {
        WindowGroup("MossForge") {
            RootView()
                .environment(store)
                .frame(minWidth: 1100, minHeight: 720)
                .tweakbench()  // live layout tweaking hook; a no-op with the bundled stand-in
        }
        .commands { ScreenCommands(store: store) }
    }
}

/// Menu-bar commands (macOS HIG): App menu Settings… (⌘,), the screens in the View menu (⌘1…⌘8),
/// and MossForge Help (⌘?) in the Help menu. Each selects the matching sidebar screen.
struct ScreenCommands: Commands {
    let store: AppStore

    var body: some Commands {
        CommandGroup(replacing: .appSettings) {
            Button("Settings…") { store.selection = .settings }.keyboardShortcut(",", modifiers: .command)
        }
        CommandGroup(after: .sidebar) {
            Divider()
            ForEach(Array(Screen.allCases.enumerated()), id: \.element) { index, screen in
                Button(screen.title) { store.selection = screen }
                    .keyboardShortcut(KeyEquivalent(Character(String(index + 1))), modifiers: .command)
            }
        }
        CommandGroup(replacing: .help) {
            Button("MossForge Help") { store.selection = .help }.keyboardShortcut("?", modifiers: .command)
        }
    }
}
