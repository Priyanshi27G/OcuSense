import React, { useEffect, useRef, useState } from "react";
import { Crop } from "lucide-react";

interface ManualRoiSelectorProps {
  imageSrc: string;
  manualBbox: [number, number, number, number] | null;
  onChangeBbox: (bbox: [number, number, number, number] | null) => void;
}

export function ManualRoiSelector({
  imageSrc,
  manualBbox,
  onChangeBbox,
}: ManualRoiSelectorProps): React.ReactElement {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [draftBox, setDraftBox] = useState<[number, number, number, number] | null>(manualBbox);

  useEffect(() => {
    setDraftBox(manualBbox);
  }, [manualBbox]);

  useEffect(() => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      drawCanvas(img, draftBox);
    };
    img.src = imageSrc;
  }, [imageSrc]);

  useEffect(() => {
    if (imgRef.current) {
      drawCanvas(imgRef.current, draftBox);
    }
  }, [draftBox]);

  function drawCanvas(img: HTMLImageElement, box: [number, number, number, number] | null): void {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const maxW = 380;
    const scale = Math.min(1, maxW / img.naturalWidth);
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    if (box) {
      const [x1, y1, x2, y2] = box;
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
      ctx.fillStyle = "rgba(16, 185, 129, 0.16)";
      ctx.fillRect(x1 * scale, y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
    }
  }

  function toNatCoords(e: React.MouseEvent<HTMLCanvasElement>): { x: number; y: number } | null {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return null;
    const rect = canvas.getBoundingClientRect();
    const scaleX = img.naturalWidth / rect.width;
    const scaleY = img.naturalHeight / rect.height;
    return {
      x: Math.max(0, Math.min(img.naturalWidth, Math.round((e.clientX - rect.left) * scaleX))),
      y: Math.max(0, Math.min(img.naturalHeight, Math.round((e.clientY - rect.top) * scaleY))),
    };
  }

  return (
    <div className="manual-roi-box">
      <div className="roi-toolbar">
        <span><Crop size={14} /> Optional: Drag on preview to override auto U-Net ROI</span>
        {draftBox && (
          <button
            type="button"
            className="btn-link"
            onClick={() => {
              setDraftBox(null);
              onChangeBbox(null);
            }}
          >
            Reset to Auto U-Net
          </button>
        )}
      </div>
      <canvas
        ref={canvasRef}
        className="roi-canvas"
        onMouseDown={(e) => {
          const pt = toNatCoords(e);
          if (pt) setDragStart(pt);
        }}
        onMouseMove={(e) => {
          if (!dragStart) return;
          const pt = toNatCoords(e);
          if (!pt) return;
          setDraftBox([
            Math.min(dragStart.x, pt.x),
            Math.min(dragStart.y, pt.y),
            Math.max(dragStart.x, pt.x),
            Math.max(dragStart.y, pt.y),
          ]);
        }}
        onMouseUp={() => {
          if (draftBox && draftBox[2] - draftBox[0] > 12 && draftBox[3] - draftBox[1] > 8) {
            onChangeBbox(draftBox);
          } else {
            setDraftBox(null);
            onChangeBbox(null);
          }
          setDragStart(null);
        }}
      />
    </div>
  );
}
