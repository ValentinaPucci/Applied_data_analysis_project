// src/types/plotly.d.ts
declare module "plotly.js-dist-min" {
  const Plotly: any;
  export default Plotly;
}

declare module "react-plotly.js" {
  import * as React from "react";
  import type { Config, Data, Layout } from "plotly.js";

  export interface PlotParams {
    data?: Data[];
    layout?: Partial<Layout>;
    config?: Partial<Config>;
    style?: React.CSSProperties;
    className?: string;
    divId?: string;
    useResizeHandler?: boolean;
    onClick?: (e: any) => void;
    onHover?: (e: any) => void;
    onInitialized?: (figure: { data: Data[]; layout: Partial<Layout> }) => void;
    onUpdate?: (figure: { data: Data[]; layout: Partial<Layout> }) => void;
    onRelayout?: (e: any) => void;
    onRedraw?: () => void;
    onSelected?: (e: any) => void;
    onDeselect?: () => void;
    // react-plotly.js also supports passing a Plotly instance
    // when using custom bundles:
    plotly?: any;
  }

  const Plot: React.ComponentType<PlotParams>;
  export default Plot;
}
