import React, { useEffect, useRef, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { Camera, CameraResultType, CameraSource } from "@capacitor/camera";
import { Camera as CameraIcon, X } from "lucide-react";

interface CameraCaptureModalProps {
  onCaptureDataUrl: (dataUrl: string) => void;
  onClose: () => void;
}

export function CameraCaptureModal({ onCaptureDataUrl, onClose }: CameraCaptureModalProps): React.ReactElement {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [error, setError] = useState<string>("");
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let active = true;

    async function startCamera(): Promise<void> {
      if (Capacitor.isNativePlatform()) {
        try {
          const photo = await Camera.getPhoto({
            quality: 90,
            allowEditing: false,
            resultType: CameraResultType.DataUrl,
            source: CameraSource.Camera,
          });
          if (active && photo.dataUrl) {
            onCaptureDataUrl(photo.dataUrl);
            onClose();
          }
        } catch (err) {
          if (active) {
            setError(err instanceof Error ? err.message : "Native camera cancelled or unavailable.");
          }
        }
        return;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        setError("Web camera API is unavailable in this browser. Use Upload Eye Photo instead.");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 720 } },
          audio: false,
        });
        if (!active) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          setReady(true);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not access camera permission.");
      }
    }

    void startCamera();
    return () => {
      active = false;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [onCaptureDataUrl, onClose]);

  function handleSnap(): void {
    const vid = videoRef.current;
    if (!vid || !vid.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = vid.videoWidth;
    canvas.height = vid.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(vid, 0, 0);
    onCaptureDataUrl(canvas.toDataURL("image/png"));
    onClose();
  }

  return (
    <div className="modal-backdrop">
      <div className="modal-card">
        <div className="modal-header">
          <h3><CameraIcon size={18} /> Lower Eyelid Guided Capture</h3>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close camera">
            <X size={18} />
          </button>
        </div>
        <p className="hint-text">
          Ask the patient to gently pull down the lower eyelid in natural daylight (avoid direct camera flash reflection).
        </p>
        {error ? (
          <div className="alert-error">{error}</div>
        ) : (
          <div className="camera-stage">
            <video ref={videoRef} autoPlay playsInline muted className="camera-video" />
            <div className="eyelid-guide-overlay">
              <div className="eyelid-oval">Align Lower Conjunctiva Here</div>
            </div>
          </div>
        )}
        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="btn-primary" disabled={!ready} onClick={handleSnap}>
            <CameraIcon size={16} /> Capture Photo
          </button>
        </div>
      </div>
    </div>
  );
}
