import SwiftUI

@main
struct ValleyApp: App {
    var body: some Scene {
        WindowGroup {
            ValleyContentView()
                .statusBarHidden(true)
        }
    }
}

struct ValleyContentView: View {
    @StateObject private var controller = ValleyController()
    @State private var showTimeDrawer = false
    @State private var showAudioDrawer = false
    @State private var showFpsDetails = false
    @State private var hudDimmed = false
    @State private var showHint = true
    @State private var fadeWorkItem: DispatchWorkItem?

    var body: some View {
        ZStack {
            MetalValleyView(controller: controller) {
                wakeHud()
            }
            .ignoresSafeArea()

            VStack(spacing: 8) {
                // Live FPS & Display Refresh Monitor (always visible once ready; tap to toggle details)
                HStack(alignment: .top) {
                    FpsMonitorPill(
                        controller: controller,
                        expanded: showFpsDetails
                    ) {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                            showFpsDetails.toggle()
                        }
                    }
                    Spacer()
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)

                if showHint {
                    Text(controller.flying
                         ? "Drag to look · Lower-left to soar · Double-tap to auto-glide"
                         : "Drag to look · Lower-left thumb to walk · Double-tap to stroll")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white.opacity(0.92))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .transition(.opacity)
                }

                Spacer()

                // Gentle Fly Altitude Controls (appear cleanly only while flying)
                if controller.flying {
                    HStack {
                        Spacer()
                        VStack(spacing: 10) {
                            AltitudeButton(systemImage: "chevron.up") { pressing in
                                controller.metalView?.setFlyVertical(pressing ? 0.85 : 0.0)
                            }
                            AltitudeButton(systemImage: "chevron.down") { pressing in
                                controller.metalView?.setFlyVertical(pressing ? -0.85 : 0.0)
                            }
                        }
                        .padding(.trailing, 18)
                        .padding(.bottom, 12)
                    }
                    .transition(.opacity.combined(with: .scale(scale: 0.92)))
                }

                // Expandable Spatial Audio & AirPods Head-Tracking Drawer
                if showAudioDrawer {
                    HStack(spacing: 10) {
                        Button {
                            controller.toggleAudio()
                            wakeHud()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: controller.audioMuted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                                Text(controller.audioMuted ? "Sound Off" : "Spatial Audio")
                                    .font(.caption.weight(.semibold))
                            }
                            .foregroundStyle(controller.audioMuted ? .white.opacity(0.65) : .black)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(controller.audioMuted ? Color.white.opacity(0.14) : Color.white, in: Capsule())
                        }
                        .buttonStyle(.plain)

                        Button {
                            controller.toggleHeadTracking()
                            wakeHud()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: controller.headTrackingEnabled ? "person.spatialaudio.fill" : "headphones")
                                Text(
                                    controller.spatialHeadTracking
                                        ? "Head Track · Live"
                                        : (controller.headTrackingEnabled ? "Head Track On" : "Head Track Off")
                                )
                                .font(.caption.weight(.semibold))
                            }
                            .foregroundStyle(controller.headTrackingEnabled && !controller.audioMuted ? .black : .white.opacity(0.75))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(
                                controller.headTrackingEnabled && !controller.audioMuted
                                    ? Color.white
                                    : Color.white.opacity(0.14),
                                in: Capsule()
                            )
                        }
                        .buttonStyle(.plain)
                        .disabled(controller.audioMuted)
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .padding(.horizontal, 18)
                    .padding(.bottom, 8)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                // Expandable 24-Hour Time-of-Day Scrubber Drawer
                if showTimeDrawer {
                    VStack(spacing: 12) {
                        HStack(spacing: 8) {
                            TimePresetButton(title: "Dawn", icon: "sunrise.fill", hour: 5.85, controller: controller)
                            TimePresetButton(title: "Day", icon: "sun.max.fill", hour: 9.4, controller: controller)
                            TimePresetButton(title: "Sunset", icon: "sunset.fill", hour: 18.25, controller: controller)
                            TimePresetButton(title: "Night", icon: "moon.stars.fill", hour: 23.5, controller: controller)
                        }

                        HStack(spacing: 12) {
                            Button {
                                controller.setTimePaused(!controller.timePaused)
                                wakeHud()
                            } label: {
                                Image(systemName: controller.timePaused ? "play.fill" : "pause.fill")
                                    .font(.caption.weight(.bold))
                                    .frame(width: 28, height: 28)
                                    .background(.white.opacity(0.14), in: Circle())
                            }
                            .buttonStyle(.plain)

                            Slider(
                                value: Binding(
                                    get: { Double(controller.hour) },
                                    set: {
                                        controller.setHour(Float($0))
                                        wakeHud()
                                    }
                                ),
                                in: 0...23.95
                            )
                            .tint(.orange)

                            Text(formattedClock(controller.hour))
                                .font(.caption.monospacedDigit().weight(.semibold))
                                .frame(width: 44, alignment: .trailing)
                        }
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .padding(.horizontal, 18)
                    .padding(.bottom, 8)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                // Minimal Floating Bottom Control Pill
                HStack(spacing: 10) {
                    // Walk / Fly Segmented Pill
                    HStack(spacing: 2) {
                        ModePillButton(title: "Walk", icon: "figure.walk", active: !controller.flying) {
                            withAnimation(.spring(response: 0.32, dampingFraction: 0.85)) {
                                controller.setFlying(false)
                            }
                            wakeHud()
                        }
                        ModePillButton(title: "Fly", icon: "bird.fill", active: controller.flying) {
                            withAnimation(.spring(response: 0.32, dampingFraction: 0.85)) {
                                controller.setFlying(true)
                            }
                            wakeHud()
                        }
                    }
                    .padding(3)
                    .background(.ultraThinMaterial, in: Capsule())

                    // Time-of-Day Pill
                    Button {
                        withAnimation(.spring(response: 0.30, dampingFraction: 0.85)) {
                            showTimeDrawer.toggle()
                            if showTimeDrawer { showAudioDrawer = false }
                        }
                        wakeHud()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: skyIcon(for: controller.hour))
                                .symbolRenderingMode(.multicolor)
                            Text(formattedClock(controller.hour))
                                .font(.subheadline.monospacedDigit().weight(.semibold))
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 9)
                        .background(.ultraThinMaterial, in: Capsule())
                    }
                    .buttonStyle(.plain)

                    // Subtle Spatial Audio & Head-Tracking Drawer Toggle
                    CircleIconButton(
                        icon: controller.audioMuted
                            ? "speaker.slash.fill"
                            : (controller.spatialHeadTracking ? "person.spatialaudio.fill" : "speaker.wave.2.fill"),
                        active: !controller.audioMuted || showAudioDrawer
                    ) {
                        withAnimation(.spring(response: 0.30, dampingFraction: 0.85)) {
                            showAudioDrawer.toggle()
                            if showAudioDrawer { showTimeDrawer = false }
                        }
                        wakeHud()
                    }

                    CircleIconButton(icon: "gyroscope", active: controller.gyroEnabled) {
                        controller.toggleGyro()
                        wakeHud()
                    }
                }
                .opacity(hudDimmed && !showTimeDrawer && !showAudioDrawer ? 0.38 : 1.0)
                .animation(.easeInOut(duration: 0.35), value: hudDimmed)
                .padding(.bottom, 16)
            }
            .opacity(controller.ready ? 1.0 : 0.0)

            if !controller.ready {
                ZStack {
                    LinearGradient(
                        colors: [Color(red: 0.05, green: 0.12, blue: 0.22), Color(red: 0.07, green: 0.20, blue: 0.24)],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                    .ignoresSafeArea()
                    VStack(spacing: 12) {
                        ProgressView()
                            .tint(.white)
                            .scaleEffect(1.1)
                        Text("Alpine Valley")
                            .font(.headline.weight(.semibold))
                            .foregroundStyle(.white.opacity(0.92))
                    }
                }
                .zIndex(10)
                .transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.35), value: controller.ready)
        .onAppear {
            DispatchQueue.main.asyncAfter(deadline: .now() + 5.0) {
                withAnimation(.easeOut(duration: 0.6)) {
                    showHint = false
                }
            }
            scheduleHudDim()
        }
    }

    private func wakeHud() {
        if hudDimmed {
            hudDimmed = false
        }
        scheduleHudDim()
    }

    private func scheduleHudDim() {
        fadeWorkItem?.cancel()
        let work = DispatchWorkItem {
            hudDimmed = true
        }
        fadeWorkItem = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 4.5, execute: work)
    }

    private func formattedClock(_ hour: Float) -> String {
        let totalMin = Int((hour * 60.0).rounded()) % (24 * 60)
        return String(format: "%02d:%02d", totalMin / 60, totalMin % 60)
    }

    private func skyIcon(for hour: Float) -> String {
        switch hour {
        case 5.0..<7.5: return "sunrise.fill"
        case 7.5..<17.0: return "sun.max.fill"
        case 17.0..<19.8: return "sunset.fill"
        default: return "moon.stars.fill"
        }
    }
}

private struct FpsMonitorPill: View {
    @ObservedObject var controller: ValleyController
    let expanded: Bool
    let onTap: () -> Void

    private var targetFps: Int {
        max(controller.displayMaxFps, 30)
    }

    private var indicatorColor: Color {
        guard controller.fps > 0 else { return .white.opacity(0.6) }
        let ratio = Double(controller.fps) / Double(targetFps)
        if ratio >= 0.90 { return Color(red: 0.30, green: 0.90, blue: 0.45) }
        if ratio >= 0.65 { return Color(red: 1.0, green: 0.80, blue: 0.25) }
        return Color(red: 1.0, green: 0.42, blue: 0.32)
    }

    var body: some View {
        Button(action: onTap) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(indicatorColor)
                        .frame(width: 7, height: 7)
                    Text(controller.fps > 0 ? "\(controller.fps)" : "--")
                        .font(.system(.caption, design: .rounded).monospacedDigit().weight(.bold))
                        .foregroundStyle(.white)
                    Text("FPS")
                        .font(.system(size: 10, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white.opacity(0.70))
                    Text("/ \(targetFps) Hz")
                        .font(.system(size: 11, weight: .medium, design: .rounded).monospacedDigit())
                        .foregroundStyle(.white.opacity(0.72))
                    if controller.frameIntervalMs > 0.1 {
                        Text(String(format: "· %.1f ms", controller.frameIntervalMs))
                            .font(.system(size: 11, weight: .medium, design: .rounded).monospacedDigit())
                            .foregroundStyle(.white.opacity(0.72))
                    }
                }

                if expanded {
                    HStack(spacing: 10) {
                        Text("Panel \(controller.displayLiveHz) Hz")
                        Text(String(format: "Submit %.1f ms", controller.renderSubmitMs))
                        if controller.edrHeadroom > 1.05 {
                            Text(String(format: "EDR %.1f×", controller.edrHeadroom))
                        }
                        if controller.lowPowerMode {
                            Text("Low Power")
                                .foregroundStyle(.yellow)
                        }
                    }
                    .font(.system(size: 10, weight: .medium, design: .rounded).monospacedDigit())
                    .foregroundStyle(.white.opacity(0.75))
                }
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 6)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: expanded ? 12 : 16, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}

private struct ModePillButton: View {
    let title: String
    let icon: String
    let active: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                Text(title)
                    .font(.subheadline.weight(.semibold))
            }
            .foregroundStyle(active ? .black : .white.opacity(0.85))
            .padding(.horizontal, 13)
            .padding(.vertical, 7)
            .background(active ? Color.white : Color.clear, in: Capsule())
        }
        .buttonStyle(.plain)
    }
}

private struct TimePresetButton: View {
    let title: String
    let icon: String
    let hour: Float
    @ObservedObject var controller: ValleyController

    var body: some View {
        Button {
            controller.setHour(hour)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.caption2)
                Text(title)
                    .font(.caption.weight(.semibold))
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 7)
            .background(.white.opacity(0.14), in: Capsule())
        }
        .buttonStyle(.plain)
    }
}

private struct CircleIconButton: View {
    let icon: String
    let active: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(active ? .white : .white.opacity(0.55))
                .frame(width: 38, height: 38)
                .background(.ultraThinMaterial, in: Circle())
        }
        .buttonStyle(.plain)
    }
}

private struct AltitudeButton: View {
    let systemImage: String
    let onPressChanged: (Bool) -> Void
    @State private var isPressing = false

    var body: some View {
        Image(systemName: systemImage)
            .font(.headline.weight(.bold))
            .foregroundStyle(.white)
            .frame(width: 44, height: 44)
            .background(.ultraThinMaterial, in: Circle())
            .scaleEffect(isPressing ? 0.92 : 1.0)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if !isPressing {
                            isPressing = true
                            onPressChanged(true)
                        }
                    }
                    .onEnded { _ in
                        isPressing = false
                        onPressChanged(false)
                    }
            )
    }
}
