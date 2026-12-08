//! Prefix cache persistence wire format and `sum64` checksum matching
//! `core/mem/prefix_file.cpp`.

use std::fs::{self, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rad_core::{RAD_E_FORMAT, RAD_E_IO, RAD_E_NOTFOUND, RAD_OK};

use crate::prefix::BlockHash;

/// Seed for `sum64` (`0xcbf29ce484222325ull` in `prefix_file.cpp`).
pub const PCACHE_SUM_SEED: u64 = 0xcbf2_9ce4_8422_2325;
/// Multiplier for `sum64` (`0x100000001b3ull` in `prefix_file.cpp`).
pub const PCACHE_SUM_PRIME: u64 = 0x0000_0100_0000_01b3;
/// High bit marking restored session ids (`kRestoredId` in `prefix_file.cpp`).
pub const K_RESTORED_ID: u64 = 1u64 << 63;

/// Checksum over 64-bit native-endian words with a `>> 29` fold, plus trailing bytes,
/// matching `sum64` in `core/mem/prefix_file.cpp:42-52` bit-for-bit.
pub fn sum64(mut h: u64, data: &[u8]) -> u64 {
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = (h ^ w).wrapping_mul(PCACHE_SUM_PRIME);
        h ^= h >> 29;
    }
    for &b in chunks.remainder() {
        h = (h ^ (b as u64)).wrapping_mul(PCACHE_SUM_PRIME);
    }
    h
}

/// Formats the identity string written in the `pcache-v120.bin` header (`file_id` in
/// `prefix_file.cpp`).
pub fn pcache_file_id(identity: &str, slot_bytes: i64, ck_bytes: i64, block_size: i64) -> String {
    format!("{identity}; slot {slot_bytes}, snapshot {ck_bytes}, block {block_size}")
}

#[inline]
pub fn age_of(now: u64, t: u64) -> u64 {
    if now > t {
        now - t
    } else {
        0
    }
}

#[inline]
pub fn stamp_of(now: u64, age: u64) -> u64 {
    now - age.min(now.saturating_sub(1))
}

/// Serialized prefix cache entry record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcacheEntry {
    pub key: BlockHash,
    pub age_ns: u64,
    pub depth: i64,
    pub n_children: u8,
    pub tokens: Vec<i32>,
    pub slot_bytes: Vec<u8>,
}

/// Serialized linear-state checkpoint record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcacheSnapshot {
    pub prefix: BlockHash,
    pub session: u64,
    pub pos: i64,
    pub age_ns: u64,
    pub ck_bytes: Vec<u8>,
}

/// Serialized session chain record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcacheSession {
    pub id: u64,
    pub n_tokens: i64,
    pub first_seen_age_ns: u64,
    pub last_used_age_ns: u64,
    pub label: Vec<u8>,
    pub chain: Vec<BlockHash>,
}

/// Complete `pcache-v120.bin` payload.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PcacheFile {
    pub entries: Vec<PcacheEntry>,
    pub snapshots: Vec<PcacheSnapshot>,
    pub sessions: Vec<PcacheSession>,
}

/// Counts and byte total returned by save/load (`PrefixCache::FileStats`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PcacheFileStats {
    pub entries: i64,
    pub snapshots: i64,
    pub sessions: i64,
    pub bytes: i64,
}

struct HashWriter<W: Write> {
    w: W,
    sum: u64,
}

impl<W: Write> HashWriter<W> {
    fn new(w: W) -> Self {
        Self {
            w,
            sum: PCACHE_SUM_SEED,
        }
    }

    fn raw(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.w.write_all(data)
    }

    fn put(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.sum = sum64(self.sum, data);
        self.raw(data)
    }

    fn put_u8(&mut self, v: u8) -> std::io::Result<()> {
        self.put(&[v])
    }

    fn put_u32(&mut self, v: u32) -> std::io::Result<()> {
        self.put(&v.to_ne_bytes())
    }

    fn put_u64(&mut self, v: u64) -> std::io::Result<()> {
        self.put(&v.to_ne_bytes())
    }

    fn put_i64(&mut self, v: i64) -> std::io::Result<()> {
        self.put(&v.to_ne_bytes())
    }

    fn put_block_hash(&mut self, h: BlockHash) -> std::io::Result<()> {
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&h.hi.to_ne_bytes());
        buf[8..].copy_from_slice(&h.lo.to_ne_bytes());
        self.put(&buf)
    }
}

struct HashReader<R: Read> {
    r: R,
    sum: u64,
}

impl<R: Read> HashReader<R> {
    fn new(r: R) -> Self {
        Self {
            r,
            sum: PCACHE_SUM_SEED,
        }
    }

    fn raw(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.r.read_exact(buf)
    }

    fn get(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        self.raw(buf)?;
        self.sum = sum64(self.sum, buf);
        Ok(())
    }

    fn get_u8(&mut self) -> std::io::Result<u8> {
        let mut b = [0u8; 1];
        self.get(&mut b)?;
        Ok(b[0])
    }

    fn get_u32(&mut self) -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        self.get(&mut b)?;
        Ok(u32::from_ne_bytes(b))
    }

    fn get_u64(&mut self) -> std::io::Result<u64> {
        let mut b = [0u8; 8];
        self.get(&mut b)?;
        Ok(u64::from_ne_bytes(b))
    }

    fn get_i64(&mut self) -> std::io::Result<i64> {
        let mut b = [0u8; 8];
        self.get(&mut b)?;
        Ok(i64::from_ne_bytes(b))
    }

    fn get_block_hash(&mut self) -> std::io::Result<BlockHash> {
        let mut b = [0u8; 16];
        self.get(&mut b)?;
        Ok(BlockHash {
            hi: u64::from_ne_bytes(b[..8].try_into().unwrap()),
            lo: u64::from_ne_bytes(b[8..].try_into().unwrap()),
        })
    }
}

/// Encodes `file` into `w` using the exact `pcache-v120.bin` binary header, record boundaries,
/// and `sum64` trailer of `core/mem/prefix_file.cpp`.
pub fn encode_pcache<W: Write>(
    w: W,
    identity: &str,
    slot_bytes: i64,
    ck_bytes: i64,
    block_size: i64,
    file: &PcacheFile,
) -> Result<(), i32> {
    if slot_bytes < 0 || ck_bytes < 0 || block_size <= 0 {
        return Err(RAD_E_FORMAT);
    }
    let id = pcache_file_id(identity, slot_bytes, ck_bytes, block_size);
    let id_bytes = id.as_bytes();
    let id_len = u32::try_from(id_bytes.len()).map_err(|_| RAD_E_FORMAT)?;

    let mut hw = HashWriter::new(w);
    hw.raw(&id_len.to_ne_bytes()).map_err(|_| RAD_E_IO)?;
    hw.raw(id_bytes).map_err(|_| RAD_E_IO)?;

    hw.put_u64(file.entries.len() as u64).map_err(|_| RAD_E_IO)?;
    hw.put_u64(file.snapshots.len() as u64)
        .map_err(|_| RAD_E_IO)?;
    hw.put_u64(file.sessions.len() as u64)
        .map_err(|_| RAD_E_IO)?;

    for e in &file.entries {
        if e.tokens.len() != block_size as usize || e.slot_bytes.len() != slot_bytes as usize {
            return Err(RAD_E_FORMAT);
        }
        hw.put_block_hash(e.key).map_err(|_| RAD_E_IO)?;
        hw.put_u64(e.age_ns).map_err(|_| RAD_E_IO)?;
        hw.put_i64(e.depth).map_err(|_| RAD_E_IO)?;
        hw.put_u8(e.n_children).map_err(|_| RAD_E_IO)?;
        let mut tok_bytes = Vec::with_capacity(e.tokens.len() * 4);
        for &t in &e.tokens {
            tok_bytes.extend_from_slice(&t.to_ne_bytes());
        }
        hw.put(&tok_bytes).map_err(|_| RAD_E_IO)?;
        hw.put(&e.slot_bytes).map_err(|_| RAD_E_IO)?;
    }

    for c in &file.snapshots {
        if c.ck_bytes.len() != ck_bytes as usize {
            return Err(RAD_E_FORMAT);
        }
        hw.put_block_hash(c.prefix).map_err(|_| RAD_E_IO)?;
        hw.put_u64(K_RESTORED_ID | c.session)
            .map_err(|_| RAD_E_IO)?;
        hw.put_i64(c.pos).map_err(|_| RAD_E_IO)?;
        hw.put_u64(c.age_ns).map_err(|_| RAD_E_IO)?;
        hw.put(&c.ck_bytes).map_err(|_| RAD_E_IO)?;
    }

    for s in &file.sessions {
        let label_len = u32::try_from(s.label.len()).map_err(|_| RAD_E_FORMAT)?;
        hw.put_u64(K_RESTORED_ID | s.id).map_err(|_| RAD_E_IO)?;
        hw.put_i64(s.n_tokens).map_err(|_| RAD_E_IO)?;
        hw.put_u64(s.first_seen_age_ns).map_err(|_| RAD_E_IO)?;
        hw.put_u64(s.last_used_age_ns).map_err(|_| RAD_E_IO)?;
        hw.put_u32(label_len).map_err(|_| RAD_E_IO)?;
        hw.put(&s.label).map_err(|_| RAD_E_IO)?;
        hw.put_u64(s.chain.len() as u64).map_err(|_| RAD_E_IO)?;
        let mut chain_bytes = Vec::with_capacity(s.chain.len() * 16);
        for &bh in &s.chain {
            chain_bytes.extend_from_slice(&bh.hi.to_ne_bytes());
            chain_bytes.extend_from_slice(&bh.lo.to_ne_bytes());
        }
        hw.put(&chain_bytes).map_err(|_| RAD_E_IO)?;
    }

    let sum = hw.sum;
    hw.raw(&sum.to_ne_bytes()).map_err(|_| RAD_E_IO)?;
    hw.w.flush().map_err(|_| RAD_E_IO)?;
    Ok(())
}

/// Decodes a `pcache-v120.bin` stream and verifies both identity and `sum64` checksum trailer.
pub fn decode_pcache<R: Read>(
    r: R,
    identity: &str,
    slot_bytes: i64,
    ck_bytes: i64,
    block_size: i64,
) -> Result<PcacheFile, i32> {
    if slot_bytes < 0 || ck_bytes < 0 || block_size <= 0 {
        return Err(RAD_E_FORMAT);
    }
    let want_id = pcache_file_id(identity, slot_bytes, ck_bytes, block_size);
    let mut hr = HashReader::new(r);

    let mut id_len_buf = [0u8; 4];
    hr.raw(&mut id_len_buf).map_err(|_| RAD_E_FORMAT)?;
    let id_len = u32::from_ne_bytes(id_len_buf) as usize;
    if id_len != want_id.len() {
        return Err(RAD_E_FORMAT);
    }
    let mut id_buf = vec![0u8; id_len];
    hr.raw(&mut id_buf).map_err(|_| RAD_E_FORMAT)?;
    if id_buf != want_id.as_bytes() {
        return Err(RAD_E_FORMAT);
    }

    let n_ent = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
    let n_ck = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
    let n_rows = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;

    let mut out = PcacheFile {
        entries: Vec::with_capacity(n_ent.min(1024) as usize),
        snapshots: Vec::with_capacity(n_ck.min(1024) as usize),
        sessions: Vec::with_capacity(n_rows.min(1024) as usize),
    };

    let mut tok_buf = vec![0u8; (block_size as usize) * 4];
    for _ in 0..n_ent {
        let key = hr.get_block_hash().map_err(|_| RAD_E_FORMAT)?;
        let age_ns = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let depth = hr.get_i64().map_err(|_| RAD_E_FORMAT)?;
        let n_children = hr.get_u8().map_err(|_| RAD_E_FORMAT)?;
        hr.get(&mut tok_buf).map_err(|_| RAD_E_FORMAT)?;
        let tokens = tok_buf
            .chunks_exact(4)
            .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut slot_data = vec![0u8; slot_bytes as usize];
        hr.get(&mut slot_data).map_err(|_| RAD_E_FORMAT)?;
        out.entries.push(PcacheEntry {
            key,
            age_ns,
            depth,
            n_children,
            tokens,
            slot_bytes: slot_data,
        });
    }

    for _ in 0..n_ck {
        let prefix = hr.get_block_hash().map_err(|_| RAD_E_FORMAT)?;
        let session = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let pos = hr.get_i64().map_err(|_| RAD_E_FORMAT)?;
        let age_ns = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let mut ck_data = vec![0u8; ck_bytes as usize];
        hr.get(&mut ck_data).map_err(|_| RAD_E_FORMAT)?;
        out.snapshots.push(PcacheSnapshot {
            prefix,
            session,
            pos,
            age_ns,
            ck_bytes: ck_data,
        });
    }

    for _ in 0..n_rows {
        let id = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let n_tokens = hr.get_i64().map_err(|_| RAD_E_FORMAT)?;
        let first_seen_age_ns = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let last_used_age_ns = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        let label_len = hr.get_u32().map_err(|_| RAD_E_FORMAT)?;
        if label_len > (1u32 << 20) {
            return Err(RAD_E_FORMAT);
        }
        let mut label = vec![0u8; label_len as usize];
        hr.get(&mut label).map_err(|_| RAD_E_FORMAT)?;
        let n_chain = hr.get_u64().map_err(|_| RAD_E_FORMAT)?;
        if n_chain > (1u64 << 32) {
            return Err(RAD_E_FORMAT);
        }
        let mut chain_bytes = vec![0u8; (n_chain as usize) * 16];
        hr.get(&mut chain_bytes).map_err(|_| RAD_E_FORMAT)?;
        let chain = chain_bytes
            .chunks_exact(16)
            .map(|c| BlockHash {
                hi: u64::from_ne_bytes(c[..8].try_into().unwrap()),
                lo: u64::from_ne_bytes(c[8..].try_into().unwrap()),
            })
            .collect();
        out.sessions.push(PcacheSession {
            id,
            n_tokens,
            first_seen_age_ns,
            last_used_age_ns,
            label,
            chain,
        });
    }

    let want_sum = hr.sum;
    let mut sum_buf = [0u8; 8];
    hr.raw(&mut sum_buf).map_err(|_| RAD_E_FORMAT)?;
    let got_sum = u64::from_ne_bytes(sum_buf);
    if got_sum != want_sum {
        return Err(RAD_E_FORMAT);
    }

    Ok(out)
}

/// Atomically writes `pcache-v120.bin` via `<path>.tmp` with mode `0600` (`O_NOFOLLOW`) and fsync.
pub fn write_pcache_file(
    path: &Path,
    identity: &str,
    slot_bytes: i64,
    ck_bytes: i64,
    block_size: i64,
    file: &PcacheFile,
) -> Result<PcacheFileStats, i32> {
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp_path = std::path::PathBuf::from(tmp_os);
    let _ = fs::remove_file(&tmp_path);

    #[cfg(unix)]
    let open_res = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&tmp_path)
    };
    #[cfg(not(unix))]
    let open_res = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path);

    let f = open_res.map_err(|_| RAD_E_IO)?;
    let res = {
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        encode_pcache(&mut bw, identity, slot_bytes, ck_bytes, block_size, file)?;
        bw.flush().map_err(|_| RAD_E_IO)?;
        let inner = bw.into_inner().map_err(|_| RAD_E_IO)?;
        inner.sync_all().map_err(|_| RAD_E_IO)?;
        let len = inner.metadata().map(|m| m.len() as i64).unwrap_or(0);
        Ok(len)
    };
    let bytes = match res {
        Ok(len) => len,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    };
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err(RAD_E_IO);
    }
    Ok(PcacheFileStats {
        entries: file.entries.len() as i64,
        snapshots: file.snapshots.len() as i64,
        sessions: file.sessions.len() as i64,
        bytes,
    })
}

/// Reads and unlinks a `pcache-v120.bin` file once (matching `PrefixCache::load`).
pub fn read_pcache_file(
    path: &Path,
    identity: &str,
    slot_bytes: i64,
    ck_bytes: i64,
    block_size: i64,
) -> Result<(PcacheFile, PcacheFileStats), i32> {
    #[cfg(unix)]
    let open_res = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
    };
    #[cfg(not(unix))]
    let open_res = OpenOptions::new().read(true).open(path);

    let f = match open_res {
        Ok(f) => f,
        Err(e) => {
            return Err(if e.kind() == std::io::ErrorKind::NotFound {
                RAD_E_NOTFOUND
            } else {
                RAD_E_IO
            });
        }
    };
    let _ = fs::remove_file(path);

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = f.metadata().map_err(|_| RAD_E_FORMAT)?;
        let euid = unsafe { libc::geteuid() };
        if !meta.file_type().is_file() || meta.uid() != euid || (meta.mode() & 0o022) != 0 {
            return Err(RAD_E_FORMAT);
        }
    }

    let bytes = f.metadata().map(|m| m.len() as i64).unwrap_or(0);
    let br = BufReader::new(f);
    let parsed = decode_pcache(br, identity, slot_bytes, ck_bytes, block_size)?;
    let stats = PcacheFileStats {
        entries: parsed.entries.len() as i64,
        snapshots: parsed.snapshots.len() as i64,
        sessions: parsed.sessions.len() as i64,
        bytes,
    };
    if stats.entries < 0 || RAD_OK != 0 {
        return Err(RAD_E_FORMAT);
    }
    Ok((parsed, stats))
}

// ------------------------------------------------------------------ C ABI

/// Computes the `pcache-v120.bin` `sum64` rolling checksum (`prefix_file.cpp`).
///
/// # Safety
/// If `n > 0`, `p` must point to `n` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_pcache_sum64(h: u64, p: *const u8, n: usize) -> u64 {
    if n == 0 || p.is_null() {
        return h;
    }
    sum64(h, std::slice::from_raw_parts(p, n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::chain_block_hash;

    #[test]
    fn sum64_matches_cpp_formula_and_c_abi() {
        // Empty input preserves seed.
        assert_eq!(sum64(PCACHE_SUM_SEED, &[]), PCACHE_SUM_SEED);

        // Multi-word + tail byte input compared directly against byte/word reference.
        let payload: Vec<u8> = (0u8..21).map(|i| i.wrapping_mul(17).wrapping_add(3)).collect();
        let mut expected = PCACHE_SUM_SEED;
        for chunk in payload.chunks_exact(8) {
            let w = u64::from_ne_bytes(chunk.try_into().unwrap());
            expected = (expected ^ w).wrapping_mul(0x100000001b3);
            expected ^= expected >> 29;
        }
        for &b in &payload[16..] {
            expected = (expected ^ (b as u64)).wrapping_mul(0x100000001b3);
        }
        let got = sum64(PCACHE_SUM_SEED, &payload);
        assert_eq!(got, expected);
        assert_eq!(
            unsafe { rad_rust_pcache_sum64(PCACHE_SUM_SEED, payload.as_ptr(), payload.len()) },
            expected
        );
    }

    #[test]
    fn pcache_binary_wire_roundtrip_and_corruption_detection() {
        let block_size = 4i64;
        let slot_bytes = 16i64;
        let ck_bytes = 12i64;
        let identity = "qwen4-test-v200";
        let toks = vec![10, 20, 30, 40];
        let k0 = chain_block_hash(BlockHash::default(), &toks, &[], 0);

        let pf = PcacheFile {
            entries: vec![PcacheEntry {
                key: k0,
                age_ns: 123_456_789,
                depth: 0,
                n_children: 2,
                tokens: toks.clone(),
                slot_bytes: (0u8..16).collect(),
            }],
            snapshots: vec![PcacheSnapshot {
                prefix: k0,
                session: 42,
                pos: 4,
                age_ns: 55_000,
                ck_bytes: vec![0xab; 12],
            }],
            sessions: vec![PcacheSession {
                id: 42,
                n_tokens: 4,
                first_seen_age_ns: 200_000,
                last_used_age_ns: 100_000,
                label: b"conv-1".to_vec(),
                chain: vec![k0],
            }],
        };

        let mut wire = Vec::new();
        encode_pcache(&mut wire, identity, slot_bytes, ck_bytes, block_size, &pf).unwrap();

        // Check exact wire length:
        // 4 + id.len() + 3*8 (counts)
        // + entry: 16 + 8 + 8 + 1 + 16 + 16 = 65
        // + snap:  16 + 8 + 8 + 8 + 12 = 52
        // + sess:  8 + 8 + 8 + 8 + 4 + 6 + 8 + 16 = 66
        // + trailer: 8
        let id = pcache_file_id(identity, slot_bytes, ck_bytes, block_size);
        assert_eq!(wire.len(), 4 + id.len() + 24 + 65 + 52 + 66 + 8);

        let decoded = decode_pcache(&wire[..], identity, slot_bytes, ck_bytes, block_size).unwrap();
        assert_eq!(decoded.entries, pf.entries);
        assert_eq!(decoded.snapshots[0].session, K_RESTORED_ID | 42);
        assert_eq!(decoded.sessions[0].id, K_RESTORED_ID | 42);
        assert_eq!(decoded.sessions[0].chain, vec![k0]);

        // Flip 1 byte in payload -> checksum mismatch.
        let mut bad = wire.clone();
        bad[4 + id.len() + 30] ^= 0x01;
        assert_eq!(
            decode_pcache(&bad[..], identity, slot_bytes, ck_bytes, block_size).unwrap_err(),
            RAD_E_FORMAT
        );

        // Wrong identity -> format error.
        assert_eq!(
            decode_pcache(&wire[..], "other-model", slot_bytes, ck_bytes, block_size).unwrap_err(),
            RAD_E_FORMAT
        );

        // Truncated -> format error.
        assert_eq!(
            decode_pcache(
                &wire[..wire.len() - 1],
                identity,
                slot_bytes,
                ck_bytes,
                block_size
            )
            .unwrap_err(),
            RAD_E_FORMAT
        );
    }
}
