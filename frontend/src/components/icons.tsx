import type { ReactNode, SVGProps } from "react";

type P = SVGProps<SVGSVGElement> & { size?: number };

function Svg({ size = 18, children, ...rest }: P & { children: ReactNode }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...rest}
    >
      {children}
    </svg>
  );
}

export const PlayIcon = (p: P) => (
  <Svg {...p}>
    <path d="M8 5.2v13.6a.6.6 0 0 0 .92.5l10.4-6.8a.6.6 0 0 0 0-1L8.92 4.7A.6.6 0 0 0 8 5.2Z" fill="currentColor" stroke="none" />
  </Svg>
);
export const StopIcon = (p: P) => (
  <Svg {...p}>
    <rect x="6.5" y="6.5" width="11" height="11" rx="2.2" fill="currentColor" stroke="none" />
  </Svg>
);
export const UndoIcon = (p: P) => (
  <Svg {...p}>
    <path d="M9 7 4.5 11.5 9 16" />
    <path d="M5 11.5h9a5 5 0 0 1 0 10h-2" />
  </Svg>
);
export const RedoIcon = (p: P) => (
  <Svg {...p}>
    <path d="m15 7 4.5 4.5L15 16" />
    <path d="M19 11.5h-9a5 5 0 0 0 0 10h2" />
  </Svg>
);
export const ExportIcon = (p: P) => (
  <Svg {...p}>
    <path d="M12 4v11" />
    <path d="m7.5 10.5 4.5 4.5 4.5-4.5" />
    <path d="M5 19.5h14" />
  </Svg>
);
export const SessionIcon = (p: P) => (
  <Svg {...p}>
    <path d="M4 8.2A2.2 2.2 0 0 1 6.2 6h3.3l2 2.2h6.3A2.2 2.2 0 0 1 20 10.4v6.4a2.2 2.2 0 0 1-2.2 2.2H6.2A2.2 2.2 0 0 1 4 16.8Z" />
  </Svg>
);
export const SettingsIcon = (p: P) => (
  <Svg {...p}>
    <path d="M5 7h7M16 7h3M5 12h2M11 12h8M5 17h9M18 17h1" />
    <circle cx="14" cy="7" r="2" />
    <circle cx="9" cy="12" r="2" />
    <circle cx="16" cy="17" r="2" />
  </Svg>
);
export const MicIcon = (p: P) => (
  <Svg {...p}>
    <rect x="9" y="3.5" width="6" height="11" rx="3" />
    <path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v2.5" />
  </Svg>
);
export const KeysIcon = (p: P) => (
  <Svg {...p}>
    <rect x="3.5" y="6.5" width="17" height="11" rx="2.4" />
    <path d="M7 10.5h.01M10.3 10.5h.01M13.6 10.5h.01M17 10.5h.01M8 14h8" />
  </Svg>
);
export const HandIcon = (p: P) => (
  <Svg {...p}>
    <path d="M5 12h14M12 5v14" />
  </Svg>
);
export const ChevronIcon = (p: P) => (
  <Svg {...p}>
    <path d="m7 10 5 5 5-5" />
  </Svg>
);
export const CloseIcon = (p: P) => (
  <Svg {...p}>
    <path d="m6.5 6.5 11 11M17.5 6.5l-11 11" />
  </Svg>
);
export const MoreIcon = (p: P) => (
  <Svg {...p}>
    <circle cx="6" cy="12" r="1.3" fill="currentColor" stroke="none" />
    <circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none" />
    <circle cx="18" cy="12" r="1.3" fill="currentColor" stroke="none" />
  </Svg>
);
export const SendIcon = (p: P) => (
  <Svg {...p}>
    <path d="M12 19V5.5M6.5 11 12 5.5 17.5 11" />
  </Svg>
);
export const TracksIcon = (p: P) => (
  <Svg {...p}>
    <path d="M6 5v14M12 5v14M18 5v14" />
    <path d="M4.2 9h3.6M10.2 14.5h3.6M16.2 8h3.6" strokeWidth={2.6} />
  </Svg>
);
export const FeedIcon = (p: P) => (
  <Svg {...p}>
    <path d="M8.5 5c-2 0-2.3 1.2-2.3 2.6v2c0 1.2-.6 2-2 2.4 1.4.4 2 1.200 2 2.400v2c0 1.400.3 2.600 2.300 2.600" />
    <path d="M15.5 5c2 0 2.3 1.2 2.3 2.600v2c0 1.200.6 2 2 2.400-1.400.4-2 1.200-2 2.400v2c0 1.400-.3 2.600-2.300 2.600" />
  </Svg>
);
export const CheckIcon = (p: P) => (
  <Svg {...p}>
    <path d="m5.5 12.5 4.2 4.200L18.5 7.500" />
  </Svg>
);
export const DownloadIcon = (p: P) => (
  <Svg {...p}>
    <path d="M12 5v10M8 11.500l4 4 4-4M6 19h12" />
  </Svg>
);
export const PlusIcon = (p: P) => (
  <Svg {...p}>
    <path d="M12 5.5v13M5.5 12h13" />
  </Svg>
);
export const MinusIcon = (p: P) => (
  <Svg {...p}>
    <path d="M5.5 12h13" />
  </Svg>
);
export const SearchIcon = (p: P) => (
  <Svg {...p}>
    <circle cx="11" cy="11" r="5.8" />
    <path d="m15.4 15.400 4.100 4.100" />
  </Svg>
);
export const StarIcon = ({ filled, ...p }: P & { filled?: boolean }) => (
  <Svg {...p}>
    <path
      d="m12 4.600 2.200 4.700 5.100.700-3.700 3.600.9 5.100L12 16.300l-4.500 2.400.9-5.100-3.700-3.600 5.100-.7L12 4.600Z"
      fill={filled ? "currentColor" : "none"}
    />
  </Svg>
);
export const DiceIcon = (p: P) => (
  <Svg {...p}>
    <rect x="4.500" y="4.500" width="15" height="15" rx="3.200" />
    <circle cx="9" cy="9" r="1.100" fill="currentColor" stroke="none" />
    <circle cx="15" cy="15" r="1.100" fill="currentColor" stroke="none" />
    <circle cx="15" cy="9" r="1.100" fill="currentColor" stroke="none" />
    <circle cx="9" cy="15" r="1.100" fill="currentColor" stroke="none" />
  </Svg>
);
export const SlidersIcon = (p: P) => (
  <Svg {...p}>
    <path d="M5 8h6M15 8h4M5 16h3M12 16h7" />
    <circle cx="13" cy="8" r="2" />
    <circle cx="10" cy="16" r="2" />
  </Svg>
);
export const RecIcon = (p: P) => (
  <Svg {...p}>
    <circle cx="12" cy="12" r="7" />
    <circle cx="12" cy="12" r="3" fill="currentColor" stroke="none" />
  </Svg>
);
export const ScenesIcon = (p: P) => (
  <Svg {...p}>
    <rect x="5" y="5" width="5.500" height="5.500" rx="1.400" />
    <rect x="13.500" y="5" width="5.500" height="5.500" rx="1.400" />
    <rect x="5" y="13.500" width="5.500" height="5.500" rx="1.400" />
    <rect x="13.500" y="13.500" width="5.500" height="5.500" rx="1.400" />
  </Svg>
);
export const FlagIcon = (p: P) => (
  <Svg {...p}>
    <path d="M7 20V5M7 5.500h9.500l-2 3.500 2 3.500H7" />
  </Svg>
);
export const RampIcon = (p: P) => (
  <Svg {...p}>
    <path d="M4.5 17.500 16 7v10.500Z" />
    <path d="M19.500 7v10.500" />
  </Svg>
);
