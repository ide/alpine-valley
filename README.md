# Alpine Valley

Real-time 3D Alpine Valley demo for iOS and macOS built on [Exact 3](https://github.com/expo/exact3) (`rev = 9111ebfa42cc40983a89b25f492c2e2b03e686c9`), featuring:

- Capability-gated ASTC block-compressed PBR textures (`exact-game-3d` / `exact-gpu-wgpu`)
- Image-based lighting (`EnvironmentMap`), negative mip LOD bias, and backlit foliage translucency
- Multi-pass FSR 3-style temporal upscaling (`Fsr3Pass`), reverse-Z depth-reprojection motion vectors (`CameraMotionPass`), and Filmic SDR / EDR tonemapping (`exact-game-upscale`)
- Procedural alpine valley day-night cycle (`DayCycle`), river water (`DecimaWaterPass`), volumetric night sky & clouds (`NightSkyCloudsPass`), cluster LOD streaming, and iOS Spatial Audio (`AVAudioEngine` + optional AirPods head tracking)

## Repository Layout

- `valley-core/` — Rust rendering runtime (`libvalley_core.a` for iOS + `valley-preview` headless macOS renderer)
- `valley-bake/` — Offline asset packer converting GLB/textures in `assets/valley/` into ASTC-compressed `ValleyApp/Resources/valley.vpak`
- `ValleyApp/` — SwiftUI / Metal iOS app (`project.yml` for [XcodeGen](https://github.com/yonaskolb/XcodeGen), `Sources/`, and `Resources/AppIcon.icon`)
- `scripts/` — Python scripts for generating/downloading scene assets (`valley_gen.py`, `build_photoreal_valley.py`, `rig_fauna.py`, `sculpt_deer.py`, `convert_cc0_fauna.py`, `ph_import.py`) and baking `ValleyApp/Resources/valley.ibl` (`hdri_bake.py`)

## Prerequisites

- Rust toolchain pinned in `rust-toolchain.toml` (`1.97.0` with `aarch64-apple-ios` and `aarch64-apple-ios-sim` targets)
- Access to the private `expo/exact3` GitHub repository (pinned via Cargo git dependency at `9111ebfa42cc40983a89b25f492c2e2b03e686c9`)
- Python 3 with `numpy`, `pillow`, `requests`, and `trimesh` (for regenerating `assets/valley/` and `valley.ibl`)
- Xcode + [XcodeGen](https://github.com/yonaskolb/XcodeGen) (for building `ValleyApp` on iOS)

## Regenerating Pre-Baked Assets

Large binary packs (`ValleyApp/Resources/valley.vpak` and `ValleyApp/Resources/valley.ibl`) are intentionally excluded from git. Regenerate them from the repository root:

```zsh
# 1. Generate scene assets in assets/valley/
python3 scripts/valley_gen.py
python3 scripts/build_photoreal_valley.py

# 2. Bake the HDRI IBL atlas into ValleyApp/Resources/valley.ibl
python3 scripts/hdri_bake.py --out ValleyApp/Resources/valley.ibl

# 3. Pack ASTC-compressed models & textures into ValleyApp/Resources/valley.vpak
cargo run --release -p valley-bake -- assets/valley ValleyApp/Resources/valley.vpak
```

## Building & Running

### macOS Headless Preview / Profiler

```zsh
cargo run --release --bin valley-preview -- --profile
```

You can also override asset paths via `VALLEY_VPAK` and `VALLEY_IBL` environment variables.

### iOS Device Build (`ValleyApp`)

```zsh
# Build the Rust static library for iOS arm64
cargo build --release -p valley-core --lib --target aarch64-apple-ios

# Generate the Xcode project and open it
cd ValleyApp && xcodegen generate && open ValleyApp.xcodeproj
```
