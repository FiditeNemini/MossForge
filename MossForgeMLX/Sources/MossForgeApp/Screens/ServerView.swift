import AppKit
import MossForgeEngine
import SwiftUI
import Tweakbench

/// Resident-server control panel — driven by the **real** `ServerController`
/// (Network.framework listener over the live engine). Start/stop binds an actual
/// socket; the log shows real requests; the bind host follows the egress policy.
struct ServerView: View {
    @Environment(AppStore.self) private var store

    private var server: ServerController { store.server }

    private let endpoints = [
        "GET  /health",
        "GET  /v1/models",
        "POST /v1/images/generations",
        "POST /v1/moss/generate",
        "POST /v1/moss/edit",
        "POST /v1/moss/enhance",
        "POST /v1/moss/caption",
        "POST /v1/moss/upscale",
    ]

    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Circle().fill(server.running ? .green : .secondary).frame(width: 9, height: 9)
                    Text(server.running
                        ? "running · \(server.bindHost):" + String(store.settings.serverPort)
                        : "stopped").font(.callout).monospacedDigit()
                }
                .tweakable("server.status")
                GroupBox {
                    row("Backend", store.backendName)
                    row("Bind host", server.bindHost)
                    row("Reachable", store.settings.egressEnabled ? "this Mac + LAN (with the token)" : "this Mac only")
                }
                .tweakable("server.info")
                if store.settings.egressEnabled {
                    GroupBox("Access token") {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(store.settings.serverToken)
                                .font(.system(.caption, design: .monospaced)).textSelection(.enabled)
                            HStack {
                                Button("Copy Token") { copy(store.settings.serverToken) }
                                Button("New Token") { store.settings.serverToken = ServerAccess.newToken() }
                                    .help("Devices using the current token stop working until they get the new one")
                            }
                            .controlSize(.small)
                            Text("Other devices send it as “Authorization: Bearer …” (the API key in OpenAI-style apps). This Mac doesn't need it.")
                                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .tweakable("server.token")
                }
                GroupBox("Endpoints") {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(endpoints, id: \.self) {
                            Text($0).font(.system(.caption, design: .monospaced))
                        }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                .tweakable("server.endpoints")
                if let err = server.lastError {
                    Label(err, systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                }
                if !store.settings.egressEnabled {
                    Label(
                        "This Mac only until you turn on Allow network access in Settings → General → Network & server.",
                        systemImage: "lock.shield"
                    ).font(.caption).foregroundStyle(.secondary)
                    .tweakable("server.note")
                }
            }.frame(width: 340)
            .tweakable("server.controls")

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Request log").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button { server.clearLog() } label: {
                        Label("Clear", systemImage: "trash")
                    }
                    .buttonStyle(.borderless).controlSize(.small)
                    .help("Clear the request log")
                    .disabled(server.log.isEmpty)
                    .tweakable("server.log.clear")
                }
                GroupBox {
                    if server.log.isEmpty {
                        Text("No requests yet.").font(.caption2).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    } else {
                        logScroll
                    }
                }
                .frame(maxHeight: .infinity)
                .tweakable("server.log.entries")
                actions.tweakable("server.buttons")
            }.frame(maxWidth: .infinity, maxHeight: .infinity)
            .tweakable("server.log")
        }.padding(16)
    }

    /// The screen's action bar, bottom right like Generate and Train: Start / Stop (⌘↩).
    private var actions: some View {
        HStack {
            Spacer()
            if server.running {
                Button { copyCurl() } label: { Label("Copy Test curl", systemImage: "doc.on.doc") }
            }
            Button { server.toggle() } label: {
                Label(server.running ? "Stop" : "Start", systemImage: server.running ? "stop.fill" : "play.fill")
                    .frame(minWidth: 80)
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.return, modifiers: .command)
        }
        .padding(.top, 6)
    }

    /// Bounded by the page height; scrolls back through earlier entries and follows
    /// the newest one (at the bottom) as requests arrive.
    private var logScroll: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(server.log) { entry in
                        Text(entry.line)
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id(entry.id)
                    }
                }
            }
            .defaultScrollAnchor(.bottom)
            .onAppear { scrollToNewest(proxy) }
            .onChange(of: server.log.last?.id) { scrollToNewest(proxy) }
        }
    }

    private func scrollToNewest(_ proxy: ScrollViewProxy) {
        guard let last = server.log.last?.id else { return }
        proxy.scrollTo(last, anchor: .bottom)
    }

    private func copyCurl() {
        let port = store.settings.serverPort
        let cmd = """
            curl -s http://127.0.0.1:\(port)/v1/moss/generate \
            -H 'Content-Type: application/json' \
            -d '{"prompt":"a red fox in snow","variant":"turbo"}' --output fox.png
            """
        copy(cmd)
    }

    private func copy(_ text: String) {
        #if canImport(AppKit)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        #endif
    }

    private func row(_ k: String, _ v: String) -> some View {
        HStack {
            Text(k).font(.caption).foregroundStyle(.secondary)
            Spacer()
            Text(v).font(.callout)
        }
    }
}
