// Scenes: eight snapshots of every track's line and mute state. Launching one lands on the
// next bar, like everything else.

import { getState, toast } from "./store";
import { tool } from "./studio";

export const SCENE_SLOTS = ["1", "2", "3", "4", "5", "6", "7", "8"] as const;

export function sceneFilled(slot: number): boolean {
  return (getState().song?.scenes ?? []).some((s) => String(s.slot) === String(slot));
}

export function launchScene(slot: number): void {
  tool("scene", { action: "launch", slot });
}

export function saveScene(slot: number): void {
  const song = getState().song;
  if (!song || Object.keys(song.tracks).length === 0) {
    toast("info", "Nothing is playing yet, so there is no scene to save.");
    return;
  }
  tool("scene", { action: "save", slot });
}

/** Number keys: 1-8 launches a filled scene, with shift it saves what is playing. */
export function sceneKey(slot: number, save: boolean): void {
  if (save) saveScene(slot);
  else if (sceneFilled(slot)) launchScene(slot);
  else if (getState().song && Object.keys(getState().song!.tracks).length > 0) toast("info", `Scene ${slot} is empty. Shift+${slot} saves what is playing there.`);
}
