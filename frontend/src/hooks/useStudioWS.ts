import { useEffect } from "react";
import { connectStudio, send, sendBinary } from "../lib/studio";

/**
 * Opens the studio WebSocket for the lifetime of the app (auto-reconnects) and routes
 * telemetry into `live`, everything else into the store. Returns the two send functions.
 */
export function useStudioWS() {
  useEffect(() => connectStudio(), []);
  return { send, sendBinary };
}
