import { useEffect, useRef } from "react";
import uPlot from "uplot";

export function Chart({ options, data }: { options: Omit<uPlot.Options, "width">; data: uPlot.AlignedData }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current!;
    const chart = new uPlot({ ...options, width: el.clientWidth }, data, el);
    const resize = new ResizeObserver(() => chart.setSize({ width: el.clientWidth, height: options.height }));
    resize.observe(el);
    return () => {
      resize.disconnect();
      chart.destroy();
    };
  }, [options, data]);
  return <div ref={ref} />;
}
