"""
Shareable URL state encoding for detection sessions.

Provides functionality to encode and decode detection view state
into URL parameters for sharing with colleagues.
"""

from __future__ import annotations

import base64
import json
import zlib
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Optional
from urllib.parse import urlencode, parse_qs, quote, unquote


@dataclass
class ViewState:
    """Represents the state of a detection view."""
    
    # Core identifiers
    symbol: str
    exchange: str
    
    # Detection reference
    detection_id: Optional[str] = None
    
    # Time range
    time_from: Optional[str] = None  # ISO format
    time_to: Optional[str] = None  # ISO format
    
    # View settings
    panels: list[str] = field(default_factory=lambda: ["depth", "orderbook"])
    zoom_level: float = 1.0
    confidence_threshold: float = 0.5
    
    # Metadata
    created_at: Optional[str] = None
    shared_by: Optional[str] = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary, excluding None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}


class SessionURLEncoder:
    """
    Encodes and decodes detection session state to shareable URLs.
    
    Features:
    - Compact URL encoding
    - Optional compression for complex states
    - Validation of decoded states
    """
    
    BASE_URL = "https://iceberg-detector.app/view"
    
    @classmethod
    def encode(cls, state: ViewState, compress: bool = False) -> str:
        """
        Encode view state to a shareable URL.
        
        Args:
            state: View state to encode
            compress: Use compression for compact URLs
        
        Returns:
            Full shareable URL
        """
        # Add creation timestamp
        if state.created_at is None:
            state.created_at = datetime.utcnow().isoformat() + "Z"
        
        if compress:
            return cls._encode_compressed(state)
        return cls._encode_simple(state)
    
    @classmethod
    def _encode_simple(cls, state: ViewState) -> str:
        """Encode state as simple URL parameters."""
        params = {
            "symbol": state.symbol,
            "exchange": state.exchange,
        }
        
        if state.detection_id:
            params["detection"] = state.detection_id
        if state.time_from:
            params["from"] = state.time_from
        if state.time_to:
            params["to"] = state.time_to
        if state.panels:
            params["panels"] = ",".join(state.panels)
        if state.zoom_level != 1.0:
            params["zoom"] = str(state.zoom_level)
        if state.confidence_threshold != 0.5:
            params["confidence"] = str(state.confidence_threshold)
        if state.shared_by:
            params["by"] = state.shared_by
        
        return f"{cls.BASE_URL}?{urlencode(params)}"
    
    @classmethod
    def _encode_compressed(cls, state: ViewState) -> str:
        """Encode state as compressed base64 for complex states."""
        state_json = json.dumps(state.to_dict(), separators=(",", ":"))
        compressed = zlib.compress(state_json.encode())
        encoded = base64.urlsafe_b64encode(compressed).decode()
        return f"{cls.BASE_URL}?s={encoded}"
    
    @classmethod
    def decode(cls, url: str) -> ViewState:
        """
        Decode a shareable URL back to view state.
        
        Args:
            url: Shareable URL to decode
        
        Returns:
            Decoded ViewState
        
        Raises:
            ValueError: If URL is invalid or cannot be decoded
        """
        # Extract query string
        if "?" not in url:
            raise ValueError("Invalid URL: no query parameters")
        
        query_string = url.split("?", 1)[1]
        params = parse_qs(query_string)
        
        # Check for compressed format
        if "s" in params:
            return cls._decode_compressed(params["s"][0])
        
        return cls._decode_simple(params)
    
    @classmethod
    def _decode_simple(cls, params: dict[str, list[str]]) -> ViewState:
        """Decode simple URL parameters to state."""
        
        def get_param(key: str, default: Any = None) -> Any:
            values = params.get(key, [])
            return values[0] if values else default
        
        symbol = get_param("symbol")
        exchange = get_param("exchange")
        
        if not symbol or not exchange:
            raise ValueError("Missing required parameters: symbol, exchange")
        
        panels_str = get_param("panels", "depth,orderbook")
        panels = panels_str.split(",") if panels_str else ["depth", "orderbook"]
        
        zoom_str = get_param("zoom", "1.0")
        confidence_str = get_param("confidence", "0.5")
        
        return ViewState(
            symbol=symbol,
            exchange=exchange,
            detection_id=get_param("detection"),
            time_from=get_param("from"),
            time_to=get_param("to"),
            panels=panels,
            zoom_level=float(zoom_str),
            confidence_threshold=float(confidence_str),
            shared_by=get_param("by"),
        )
    
    @classmethod
    def _decode_compressed(cls, encoded: str) -> ViewState:
        """Decode compressed base64 state."""
        try:
            compressed = base64.urlsafe_b64decode(encoded)
            state_json = zlib.decompress(compressed).decode()
            state_dict = json.loads(state_json)
            return ViewState(**state_dict)
        except Exception as e:
            raise ValueError(f"Failed to decode compressed state: {e}")
    
    @classmethod
    def create_share_data(cls, state: ViewState) -> dict[str, Any]:
        """
        Create share data including URL and metadata.
        
        Returns:
            Dictionary with url, state, and copy instructions
        """
        url = cls.encode(state)
        compressed_url = cls.encode(state, compress=True)
        
        # Use shorter URL
        final_url = compressed_url if len(compressed_url) < len(url) else url
        
        return {
            "url": final_url,
            "short_url": final_url if len(final_url) < 100 else compressed_url,
            "state": state.to_dict(),
            "created_at": state.created_at,
            "expires_in": "7 days",  # Informational
            "copy_instruction": "📋 Click to copy URL to clipboard",
        }
    
    @classmethod
    def validate_url(cls, url: str) -> tuple[bool, Optional[str]]:
        """
        Validate if a URL is a valid shareable detection URL.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            if not url.startswith(cls.BASE_URL):
                return False, f"URL must start with {cls.BASE_URL}"
            
            state = cls.decode(url)
            
            if not state.symbol:
                return False, "Missing symbol in URL"
            if not state.exchange:
                return False, "Missing exchange in URL"
            
            return True, None
        except Exception as e:
            return False, str(e)


# Convenience functions
def create_share_url(
    symbol: str,
    exchange: str,
    detection_id: Optional[str] = None,
    time_from: Optional[datetime] = None,
    time_to: Optional[datetime] = None,
    **kwargs: Any,
) -> str:
    """
    Create a shareable URL for a detection session.
    
    Args:
        symbol: Trading symbol (e.g., "BTC-USDT")
        exchange: Exchange name (e.g., "BINANCE")
        detection_id: Optional specific detection ID
        time_from: Optional start time
        time_to: Optional end time
        **kwargs: Additional view settings
    
    Returns:
        Shareable URL string
    """
    state = ViewState(
        symbol=symbol,
        exchange=exchange,
        detection_id=detection_id,
        time_from=time_from.isoformat() + "Z" if time_from else None,
        time_to=time_to.isoformat() + "Z" if time_to else None,
        **kwargs,
    )
    return SessionURLEncoder.encode(state)


def parse_share_url(url: str) -> ViewState:
    """
    Parse a shareable URL and return the view state.
    
    Args:
        url: Shareable URL to parse
    
    Returns:
        Decoded ViewState
    """
    return SessionURLEncoder.decode(url)
