import { Component, useEffect, useMemo, useState, type ReactNode } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { PerformanceMonitor } from "@react-three/drei";
import * as THREE from "three";
import { INK } from "../lib/theme";
import { F, bendX, bendY, conduct } from "../stage/shared";
import { createSystems, route } from "../stage/systems";
import type { Trigger } from "../types";

/*
  The stage: you fly down a tunnel that keeps time. Rings pass twice per beat.
    floor    bass     a road that lights up, each note a cell riding toward you
    ceiling  chords   stacked translucent planes, coloured by chord quality
    walls    arp/lead neon ribbons placed around the axis by pitch
    rim      drums    shockwave rings (kick, snare) and sparks (hats, percussion)
    centre   voice    an iridescent ring; turns helium-peach while you hold talk
*/

const look = new THREE.Vector3();
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function Scene() {
  const systems = useMemo(createSystems, []);
  useEffect(() => () => systems.dispose(), [systems]);
  const onTrigger = useMemo(() => (t: Trigger) => route(systems, t), [systems]);

  useFrame((state, dt) => {
    conduct(dt, onTrigger);
    systems.tunnel.update();
    systems.highway.update();
    systems.slabs.update();
    systems.ribbons.update();
    systems.shocks.update();
    systems.sparks.update();
    systems.dust.update();
    systems.voice.update();
    systems.halo.update();

    const cam = state.camera as THREE.PerspectiveCamera;
    const sway = reducedMotion ? 0.25 : 1;
    cam.position.set(Math.sin(F.t * 0.23) * 0.5 * sway, 0.25 + Math.cos(F.t * 0.19) * 0.3 * sway, F.kick * 0.28 * sway);
    look.set(bendX(42, F.t) * 0.55, bendY(42, F.t) * 0.55, -42);
    cam.lookAt(look);
    cam.rotateZ(Math.sin(F.t * 0.11) * 0.045 * sway);

    const aspect = state.size.width / Math.max(1, state.size.height);
    const base = aspect < 0.8 ? 94 : aspect < 1.25 ? 80 : 68;
    const fov = base + F.kick * 1.3 * sway - F.listen * 6;
    if (Math.abs(cam.fov - fov) > 0.02) {
      cam.fov = fov;
      cam.updateProjectionMatrix();
    }
  });

  return (
    <>
      <color attach="background" args={[INK]} />
      <primitive object={systems.halo.object} />
      <primitive object={systems.dust.object} />
      <primitive object={systems.highway.object} />
      <primitive object={systems.tunnel.object} />
      <primitive object={systems.slabs.object} />
      <primitive object={systems.ribbons.object} />
      <primitive object={systems.shocks.object} />
      <primitive object={systems.sparks.object} />
      <primitive object={systems.voice.object} />
    </>
  );
}

/** If WebGL is unavailable the HUD still works over a quiet gradient. */
class StageBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(err: unknown) {
    console.warn("3D stage unavailable", err);
  }
  render() {
    if (this.state.failed) {
      return (
        <div
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(60% 50% at 50% 46%, rgba(255,177,153,0.18), transparent 70%), radial-gradient(90% 80% at 50% 50%, rgba(124,108,255,0.16), transparent 75%), #07060d",
          }}
        />
      );
    }
    return this.props.children;
  }
}

export default function Stage3D() {
  const maxDpr = Math.min(window.devicePixelRatio || 1, 1.5);
  const [dpr, setDpr] = useState(maxDpr);
  return (
    <StageBoundary>
      <Canvas
        flat
        dpr={dpr}
        gl={{ antialias: true, alpha: false, depth: false, stencil: false, powerPreference: "high-performance" }}
        camera={{ fov: 68, near: 0.1, far: 500, position: [0, 0.25, 0] }}
        style={{ position: "absolute", inset: 0 }}
        aria-hidden="true"
      >
        <PerformanceMonitor onDecline={() => setDpr(1)} onIncline={() => setDpr(maxDpr)} flipflops={3} />
        <Scene />
      </Canvas>
    </StageBoundary>
  );
}
