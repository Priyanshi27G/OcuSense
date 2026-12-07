import React, { useEffect, useRef } from "react";
import L from "leaflet";
import type { GeoFacilityPoint } from "../types/api";

interface GeoMapProps {
  facilities: GeoFacilityPoint[];
}

export function GeoMap({ facilities }: GeoMapProps): React.ReactElement {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    if (!mapRef.current) {
      mapRef.current = L.map(containerRef.current, { zoomControl: true }).setView([22.79, 75.72], 10);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 18,
      }).addTo(mapRef.current);
    }

    const map = mapRef.current;
    // Clear existing circle markers
    map.eachLayer((layer) => {
      if (layer instanceof L.CircleMarker) {
        map.removeLayer(layer);
      }
    });

    const colorMap: Record<string, string> = {
      high: "#e11d48",
      moderate: "#f59e0b",
      low: "#10b981",
    };

    facilities.forEach((f) => {
      const col = colorMap[f.risk_level] || "#0284c7";
      L.circleMarker([f.lat, f.lon], {
        radius: 10 + Math.min(12, f.total * 2),
        color: col,
        fillColor: col,
        fillOpacity: 0.45,
        weight: 2.5,
      })
        .bindPopup(
          `<strong>${f.name}</strong> (${f.block})<br/>` +
            `Screenings: ${f.total}<br/>` +
            `Anaemic: ${f.anemic_count} (${Math.round(f.anemic_rate * 100)}%)<br/>` +
            `Mean Hb: ${f.mean_hb ?? "-"} g/dL<br/>` +
            `Risk: <b>${f.risk_level.toUpperCase()}</b>`
        )
        .addTo(map);
    });
  }, [facilities]);

  useEffect(() => {
    return () => {
      if (mapRef.current) {
        mapRef.current.remove();
        mapRef.current = null;
      }
    };
  }, []);

  return <div ref={containerRef} className="leaflet-map-container" />;
}
