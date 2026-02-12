"""Ogg Opus page encoder/decoder for PersonaPlex WebSocket protocol.

The PersonaPlex server exchanges audio as Ogg Opus pages (not raw Opus frames).
Each WebSocket message has a 1-byte type prefix, and audio messages (0x01) contain
one or more Ogg pages as the payload.

This module handles:
  - Building the mandatory BOS (OpusHead) and Tags (OpusTags) header pages
  - Wrapping raw Opus packets into Ogg audio pages
  - Parsing incoming Ogg pages to extract raw Opus packets for opuslib decoding

Reference: RFC 7845 (Ogg Encapsulation for Opus), RFC 3533 (Ogg framing)
"""

import struct
import array


# ---------------------------------------------------------------------------
#  Ogg CRC lookup table (polynomial 0x04c11db7)
# ---------------------------------------------------------------------------
_CRC_TABLE: list[int] = []


def _build_crc_table() -> list[int]:
    table = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            if r & 0x80000000:
                r = ((r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                r = (r << 1) & 0xFFFFFFFF
        table.append(r)
    return table


_CRC_TABLE = _build_crc_table()


def _ogg_crc(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = ((crc << 8) ^ _CRC_TABLE[((crc >> 24) & 0xFF) ^ b]) & 0xFFFFFFFF
    return crc


# ---------------------------------------------------------------------------
#  Low-level Ogg page builder
# ---------------------------------------------------------------------------

def _build_ogg_page(
    header_type: int,
    granule_pos: int,
    serial: int,
    page_seq: int,
    segments: list[bytes],
) -> bytes:
    """Build a single Ogg page from segment data.

    Args:
        header_type: 0x02 = BOS (beginning of stream), 0x04 = EOS, 0x00 = normal
        granule_pos: absolute granule position (sample count for Opus at 48kHz)
        serial: stream serial number
        page_seq: page sequence counter
        segments: list of raw segment payloads (each <= 255 bytes for simple case)
    """
    # Build segment table.  Each segment payload is split into 255-byte lacing
    # values with a terminating value < 255.
    seg_table = bytearray()
    body = bytearray()
    for seg in segments:
        remaining = len(seg)
        while remaining >= 255:
            seg_table.append(255)
            remaining -= 255
        seg_table.append(remaining)
        body.extend(seg)

    num_segments = len(seg_table)

    # Page header (27 bytes) + segment table + body
    # We write CRC as 0 first, compute, then patch.
    header = bytearray()
    header.extend(b"OggS")                            # capture pattern
    header.append(0)                                   # version
    header.append(header_type)                         # header type
    header.extend(struct.pack("<q", granule_pos))      # granule position (signed 64-bit LE)
    header.extend(struct.pack("<I", serial))           # serial number
    header.extend(struct.pack("<I", page_seq))         # page sequence number
    header.extend(b"\x00\x00\x00\x00")                # CRC placeholder
    header.append(num_segments)                        # number of segments
    header.extend(seg_table)                           # segment table

    page = bytes(header) + bytes(body)

    # Compute and patch CRC
    crc = _ogg_crc(page)
    page = page[:22] + struct.pack("<I", crc) + page[26:]

    return page


# ---------------------------------------------------------------------------
#  OggOpusEncoder — wraps raw Opus frames into Ogg pages
# ---------------------------------------------------------------------------

class OggOpusEncoder:
    """Wraps raw Opus packets (from opuslib.Encoder) into Ogg Opus pages.

    Produces the mandatory BOS + Tags header pages on init, then wraps
    audio packets into streaming pages.

    Args:
        sample_rate: Input sample rate declared in OpusHead (e.g. 24000).
        channels: Number of audio channels (1 for mono).
        frames_per_page: How many Opus frames to pack per Ogg page.
            The PersonaPlex frontend uses 2 (two 20ms frames = 40ms per page).
        frame_duration_ms: Duration of each Opus frame in milliseconds.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        channels: int = 1,
        frames_per_page: int = 2,
        frame_duration_ms: int = 20,
        serial: int = 1,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.frames_per_page = frames_per_page
        self.frame_duration_ms = frame_duration_ms
        self.serial = serial

        # Granule position tracks at 48kHz per Opus spec (RFC 7845 §4)
        self._samples_per_frame_48k = 48000 * frame_duration_ms // 1000  # 960 for 20ms
        self._granule_pos = 0
        self._page_seq = 0
        self._pending_packets: list[bytes] = []

        # Pre-build header pages
        self._bos_page = self._make_bos_page()
        self._tags_page = self._make_tags_page()

    def get_header_pages(self) -> bytes:
        """Return the BOS + Tags pages that must be sent before any audio."""
        return self._bos_page + self._tags_page

    def encode_packet(self, opus_packet: bytes) -> bytes | None:
        """Accept a raw Opus packet and return an Ogg page when ready.

        Returns None if more packets are needed to fill the page, or the
        complete Ogg page bytes when frames_per_page packets have accumulated.
        """
        self._pending_packets.append(opus_packet)
        if len(self._pending_packets) >= self.frames_per_page:
            return self._flush_page()
        return None

    def flush(self) -> bytes | None:
        """Flush any remaining buffered packets as a partial page."""
        if self._pending_packets:
            return self._flush_page()
        return None

    def _flush_page(self) -> bytes:
        self._granule_pos += len(self._pending_packets) * self._samples_per_frame_48k
        page = _build_ogg_page(
            header_type=0x00,
            granule_pos=self._granule_pos,
            serial=self.serial,
            page_seq=self._page_seq,
            segments=self._pending_packets,
        )
        self._page_seq += 1
        self._pending_packets = []
        return page

    def _make_bos_page(self) -> bytes:
        """OpusHead packet wrapped in a BOS Ogg page (RFC 7845 §5.1)."""
        # OpusHead: 19 bytes
        opus_head = bytearray()
        opus_head.extend(b"OpusHead")       # magic
        opus_head.append(1)                  # version
        opus_head.append(self.channels)      # channel count
        opus_head.extend(struct.pack("<H", 312))  # pre-skip (312 samples, matches frontend)
        opus_head.extend(struct.pack("<I", self.sample_rate))  # input sample rate
        opus_head.extend(struct.pack("<h", 0))  # output gain
        opus_head.append(0)                  # channel mapping family

        page = _build_ogg_page(
            header_type=0x02,  # BOS
            granule_pos=0,
            serial=self.serial,
            page_seq=self._page_seq,
            segments=[bytes(opus_head)],
        )
        self._page_seq += 1
        return page

    def _make_tags_page(self) -> bytes:
        """OpusTags packet wrapped in an Ogg page (RFC 7845 §5.2)."""
        opus_tags = bytearray()
        opus_tags.extend(b"OpusTags")
        vendor = b"reachy-personaplex"
        opus_tags.extend(struct.pack("<I", len(vendor)))
        opus_tags.extend(vendor)
        opus_tags.extend(struct.pack("<I", 0))  # no user comments

        page = _build_ogg_page(
            header_type=0x00,
            granule_pos=0,
            serial=self.serial,
            page_seq=self._page_seq,
            segments=[bytes(opus_tags)],
        )
        self._page_seq += 1
        return page


# ---------------------------------------------------------------------------
#  OggOpusDecoder — extracts raw Opus packets from Ogg pages
# ---------------------------------------------------------------------------

class OggOpusDecoder:
    """Parses Ogg pages and extracts raw Opus packets for opuslib decoding.

    Handles the BOS/Tags header pages transparently (skips them).
    Returns only audio Opus packets ready for opuslib.Decoder.decode().
    """

    def __init__(self) -> None:
        self._header_pages_seen = 0

    def decode_page(self, data: bytes) -> list[bytes]:
        """Parse an Ogg page (or concatenated pages) and return raw Opus packets.

        Args:
            data: Raw bytes of one or more Ogg pages.

        Returns:
            List of raw Opus packets (may be empty if only headers were found).
        """
        packets: list[bytes] = []
        offset = 0

        while offset < len(data):
            # Find next OggS sync
            idx = data.find(b"OggS", offset)
            if idx == -1:
                break
            offset = idx

            # Minimum Ogg page header is 27 bytes
            if offset + 27 > len(data):
                break

            # Parse header
            # version = data[offset + 4]
            header_type = data[offset + 5]
            # granule_pos = struct.unpack_from("<q", data, offset + 6)[0]
            # serial = struct.unpack_from("<I", data, offset + 14)[0]
            # page_seq = struct.unpack_from("<I", data, offset + 18)[0]
            num_segments = data[offset + 26]

            if offset + 27 + num_segments > len(data):
                break

            # Read segment table
            seg_table = data[offset + 27: offset + 27 + num_segments]
            body_start = offset + 27 + num_segments
            body_size = sum(seg_table)

            if body_start + body_size > len(data):
                break

            body = data[body_start: body_start + body_size]

            # Skip BOS and early header pages (OpusHead, OpusTags)
            is_bos = (header_type & 0x02) != 0
            if is_bos or self._header_pages_seen < 2:
                if is_bos or (body[:8] == b"OpusTags"):
                    self._header_pages_seen += 1
                    offset = body_start + body_size
                    continue

            # Extract individual packets from segments.
            # Segments of 255 bytes are continued; a segment < 255 terminates a packet.
            packet_buf = bytearray()
            seg_offset = 0
            for seg_len in seg_table:
                packet_buf.extend(body[seg_offset: seg_offset + seg_len])
                seg_offset += seg_len
                if seg_len < 255:
                    if packet_buf:
                        packets.append(bytes(packet_buf))
                    packet_buf = bytearray()

            # If segments ended on a 255 boundary, the packet continues on the next page.
            # For streaming audio this is rare, but handle gracefully.
            if packet_buf:
                packets.append(bytes(packet_buf))

            offset = body_start + body_size

        return packets

    def reset(self) -> None:
        """Reset header tracking for a new stream."""
        self._header_pages_seen = 0
