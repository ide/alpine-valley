//! High-resolution preview & 4K upscaling comparison generator for `valley-core`.
//! Default mode: renders 2560x1440 frames across Dawn, Morning, Sunset, Night, and soaring Aerial Flight.
//! `--compare4k`: renders 3840x2160 Native, Bilinear, and FSR 3.1 + RCAS in the photorealistic valley style!

use exact_gpu_device::Capabilities;
use exact_gpu_wgpu::WgpuDevice;
use std::fs;
use std::path::Path;
use valley_core::{UpscaleMode, ValleyEngine};

fn write_ppm(path: &str, w: u32, h: u32, rgba: &[u8]) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.reserve((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
    }
    fs::write(path, out).expect("write ppm");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let vpak_path = std::env::var("VALLEY_VPAK")
        .unwrap_or_else(|_| "ValleyApp/Resources/valley.vpak".to_string());
    let ibl_path = std::env::var("VALLEY_IBL")
        .unwrap_or_else(|_| "ValleyApp/Resources/valley.ibl".to_string());
    let vpak = Path::new(&vpak_path);
    let ibl = Path::new(&ibl_path);

    if args.iter().any(|a| a == "--profile") {
        let size = [786u32, 1704u32]; // 2x Retina iPhone display (524x1136 FSR3 Quality render)
        let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC))
            .expect("headless gpu");
        let t0 = std::time::Instant::now();
        let mut engine = ValleyEngine::new(vpak, ibl, size, gpu, false).expect("ValleyEngine::new");
        println!("STARTUP_MS: {:.1}", t0.elapsed().as_secs_f64() * 1000.0);
        engine.state.time_paused = true;
        engine.state.hour = 9.4;
        for f in 0..25 {
            let tf = std::time::Instant::now();
            let (telem, bytes) = engine.render_step(1.0 / 60.0, f >= 20);
            if f == 24 {
                write_ppm("/tmp/iphone_2x.ppm", size[0], size[1], &bytes.unwrap());
            }
            if f < 6 || f >= 20 {
                println!(
                    "frame {:02}: wall={:.2}ms smooth={:.2}ms",
                    f,
                    tf.elapsed().as_secs_f64() * 1000.0,
                    telem.frame_ms
                );
            }
        }
        return;
    }

    if args.iter().any(|a| a == "--compare4k") {
        let size = [3840u32, 2160u32];
        let modes = [
            ("native", UpscaleMode::Native, 12u32),
            ("bilinear", UpscaleMode::Bilinear, 12u32),
            ("fsr3", UpscaleMode::Fsr3, 24u32),
        ];
        for (name, mode, settle) in modes {
            let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC)).expect("headless gpu");
            let mut engine = ValleyEngine::new_with_mode(vpak, ibl, size, gpu, false, mode).expect("ValleyEngine");
            engine.state.time_paused = true;
            engine.state.hour = 9.4;
            for _ in 0..22 {
                let _ = engine.render_step(1.0 / 30.0, false);
            }
            for _ in 0..settle {
                let _ = engine.render_step(0.0, false);
            }
            let (telem, bytes) = engine.render_step(0.0, true);
            let path = format!("/tmp/valley_4k_{name}.ppm");
            write_ppm(&path, size[0], size[1], &bytes.unwrap());
            println!("Rendered 4K {name} ({path}): ms={:.1}", telem.frame_ms);
        }
        return;
    }

    let size = [2560u32, 1440u32];
    let gpu = pollster::block_on(WgpuDevice::new(Capabilities::TEXTURE_COMPRESSION_ASTC)).expect("headless gpu");
    let mut engine = ValleyEngine::new(vpak, ibl, size, gpu, false).expect("ValleyEngine::new");
    engine.state.time_paused = true;

    // Stream all GPU assets resident before capturing previews
    for _ in 0..22 {
        let _ = engine.render_step(1.0 / 30.0, false);
    }

    let shots = [
        ("dawn", 5.85_f32),
        ("morning", 9.4_f32),
        ("sunset", 18.25_f32),
        ("night", 23.5_f32),
    ];

    for (name, hour) in shots {
        engine.state.hour = hour;
        for _ in 0..19 {
            let _ = engine.render_step(1.0 / 30.0, false);
        }
        let (telem, bytes) = engine.render_step(1.0 / 30.0, true);
        let path = format!("/tmp/valley_web_{name}.ppm");
        write_ppm(&path, size[0], size[1], &bytes.unwrap());
        println!(
            "Rendered {path}: hour={:.2} ms={:.1} river={:.1}m wind={:.2}",
            telem.hour, telem.frame_ms, telem.river_dist_m, telem.wind_gust
        );
    }

    // TRUE soaring Aerial Fly-mode panorama high above the alpine river valley!
    engine.state.hour = 9.8;
    engine.teleport_eye([-2.5, 25.0, -25.0], 0.22, -0.20, true);
    for _ in 0..20 {
        let _ = engine.render_step(1.0 / 30.0, false);
    }
    let (telem, bytes) = engine.render_step(1.0 / 30.0, true);
    let fly_path = "/tmp/valley_web_fly.ppm";
    write_ppm(fly_path, size[0], size[1], &bytes.unwrap());
    println!(
        "Rendered {fly_path}: hour={:.2} alt={:.1}m ms={:.1}",
        telem.hour, telem.altitude_m, telem.frame_ms
    );
}
