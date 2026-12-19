import SwiftUI

struct HardwareSnapshot: Decodable {
    let chip: String
    let ram_gib: Double
    let swap_used_mib: Double
    let vm_pressure_level: Int
}

struct WorkerSnapshot: Decodable {
    let model_id: String
    let phys_footprint_gib: Double
    let in_flight: Int
}

struct StatusResponse: Decodable {
    let hardware: HardwareSnapshot
    let swap_delta_mib: Double
    let workers: [WorkerSnapshot]
}

@MainActor
final class MacFlashMonitor: ObservableObject {
    @Published var running = false
    @Published var physText = "0.00 GiB"
    @Published var swapText = "+0.0 MiB"
    @Published var activeModel = "Idle"
    @Published var pressureLabel = "Normal"

    private let baseURL = URL(string: "http://127.0.0.1:8000")!
    private var timer: Timer?

    init() {
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.refresh()
            }
        }
    }

    func refresh() {
        let url = baseURL.appendingPathComponent("api/status")
        Task {
            do {
                let (data, _) = try await URLSession.shared.data(from: url)
                let status = try JSONDecoder().decode(StatusResponse.self, from: data)
                let totalPhys = status.workers.reduce(0.0) { $0 + $1.phys_footprint_gib }
                self.running = true
                self.physText = String(format: "%.2f GiB", totalPhys)
                self.swapText = String(format: "%+.1f MiB", status.swap_delta_mib)
                self.activeModel = status.workers.first?.model_id ?? "Idle"
                self.pressureLabel = status.hardware.vm_pressure_level >= 4
                    ? "Critical"
                    : (status.hardware.vm_pressure_level >= 2 ? "Warn" : "Normal")
            } catch {
                self.running = false
                self.activeModel = "Stopped"
            }
        }
    }

    func openDashboard() {
        NSWorkspace.shared.open(baseURL.appendingPathComponent("ui"))
    }

    private func resolveMacFlashExecutable() -> (URL, [String]) {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        var candidates = [
            "/opt/homebrew/bin/macflash",
            "/usr/local/bin/macflash",
            "\(home)/.local/bin/macflash",
        ]
        // Also support running MacFlash.app straight out of packaging/macos-menubar/
        let repoCandidate = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("macflash").path
        candidates.append(repoCandidate)

        for path in candidates where fm.isExecutableFile(atPath: path) {
            return (URL(fileURLWithPath: path), [])
        }
        return (URL(fileURLWithPath: "/usr/bin/env"), ["macflash"])
    }

    func runCLI(_ args: [String]) {
        let proc = Process()
        let (execURL, prefix) = resolveMacFlashExecutable()
        proc.executableURL = execURL
        proc.arguments = prefix + args
        var env = ProcessInfo.processInfo.environment
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let extraPath = "/opt/homebrew/bin:/usr/local/bin:\(home)/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        env["PATH"] = env["PATH"].map { "\(extraPath):\($0)" } ?? extraPath
        proc.environment = env
        try? proc.run()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            self.refresh()
        }
    }

    func rescan() {
        var req = URLRequest(url: baseURL.appendingPathComponent("api/models/rescan"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data("{}".utf8)
        Task {
            _ = try? await URLSession.shared.data(for: req)
            self.refresh()
        }
    }
}

@main
struct MacFlashMenuBarApp: App {
    @StateObject private var monitor = MacFlashMonitor()

    var body: some Scene {
        MenuBarExtra("MacFlash", systemImage: monitor.running ? "bolt.circle.fill" : "bolt.circle") {
            Text(monitor.running ? "MacFlash: Running (\(monitor.pressureLabel))" : "MacFlash: Stopped")
                .font(.headline)
            Divider()
            Text("Model: \(monitor.activeModel)")
            Text("Phys RAM: \(monitor.physText) | ΔSwap: \(monitor.swapText)")
            Divider()
            Button("Open Dashboard") { monitor.openDashboard() }
            Button("Rescan Models") { monitor.rescan() }
                .disabled(!monitor.running)
            if monitor.running {
                Button("Stop Daemon") { monitor.runCLI(["down"]) }
            } else {
                Button("Start Daemon") { monitor.runCLI(["up"]) }
            }
            Divider()
            Button("Quit Menu Bar") { NSApplication.shared.terminate(nil) }
        }
    }
}
