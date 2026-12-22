import type {
  LimeContribution,
  LimeDirection,
  LimeExplanation,
  LimeFidelityLevel,
  LimeImage,
  LimeImageKind,
  LimeNarrativeWarning,
  LimePlainLanguage,
  LimePlainRegion,
} from '../../api/types';

export type {
  LimeContribution,
  LimeDirection,
  LimeExplanation,
  LimeFidelityLevel,
  LimeImage,
  LimeImageKind,
  LimeNarrativeWarning,
  LimePlainLanguage,
  LimePlainRegion,
};

export interface LimePanelProps {
  batchId: number;
  trackId: number;
}

export interface LimeSummaryProps {
  explanation: LimeExplanation;
}

export interface LimeInfluentialRegionsProps {
  explanation: LimeExplanation;
}

export interface LimeContributionsTableProps {
  explanation: LimeExplanation;
}

export interface LimeVisualizationsProps {
  explanation: LimeExplanation;
  trackId: number;
}

export interface LimeTechnicalDetailsProps {
  explanation: LimeExplanation;
}

export interface LimeImageCardProps {
  image: LimeImage;
  title: string;
  description: string;
  trackId: number;
  criterionLabel: string;
  markers: LimeRegionMarker[];
  onZoom: () => void;
}

export interface LimeRegionMarker {
  region: LimeContribution;
  leftPercent: number;
  topPercent: number;
  isTop: boolean;
}
