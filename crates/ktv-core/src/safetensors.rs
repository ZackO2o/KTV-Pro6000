//! Zero-dependency Hugging Face `.safetensors` header parser for direct unmodified weight loading.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub data_end: u64,
}

#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    pub data_base_offset: u64,
    pub tensors: HashMap<String, TensorDesc>,
}

impl SafetensorsHeader {
    pub fn read_from_path(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        if hdr_len > 256 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "safetensors header exceeds 256 MiB safety bound",
            ));
        }
        let mut json_buf = vec![0u8; hdr_len as usize];
        f.read_exact(&mut json_buf)?;
        let json_str = std::str::from_utf8(&json_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tensors = parse_safetensors_json(json_str)?;
        Ok(Self {
            data_base_offset: 8 + hdr_len,
            tensors,
        })
    }
}

/// Minimal zero-dependency parser for the flat `{ name: { dtype, shape, data_offsets } }` schema.
fn parse_safetensors_json(s: &str) -> io::Result<HashMap<String, TensorDesc>> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let skip_ws = |idx: &mut usize| {
        while *idx < bytes.len() && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    let parse_str = |idx: &mut usize| -> io::Result<String> {
        skip_ws(idx);
        if *idx >= bytes.len() || bytes[*idx] != b'"' {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected string"));
        }
        *idx += 1;
        let mut out = String::new();
        while *idx < bytes.len() {
            let b = bytes[*idx];
            *idx += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' && *idx < bytes.len() {
                let esc = bytes[*idx];
                *idx += 1;
                out.push(esc as char);
            } else {
                out.push(b as char);
            }
        }
        Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unterminated string"))
    };
    let parse_u64 = |idx: &mut usize| -> io::Result<u64> {
        skip_ws(idx);
        let start = *idx;
        while *idx < bytes.len() && bytes[*idx].is_ascii_digit() {
            *idx += 1;
        }
        std::str::from_utf8(&bytes[start..*idx])
            .ok()
            .and_then(|n| n.parse::<u64>().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expected integer"))
    };
    let skip_value = |idx: &mut usize| -> io::Result<()> {
        skip_ws(idx);
        if *idx >= bytes.len() {
            return Ok(());
        }
        match bytes[*idx] {
            b'"' => {
                let _ = parse_str(idx)?;
            }
            b'{' | b'[' => {
                let open = bytes[*idx];
                let close = if open == b'{' { b'}' } else { b']' };
                let mut depth = 0usize;
                let mut in_str = false;
                while *idx < bytes.len() {
                    let b = bytes[*idx];
                    *idx += 1;
                    if in_str {
                        if b == b'\\' {
                            *idx += 1;
                        } else if b == b'"' {
                            in_str = false;
                        }
                        continue;
                    }
                    if b == b'"' {
                        in_str = true;
                    } else if b == open {
                        depth += 1;
                    } else if b == close {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
            }
            _ => {
                while *idx < bytes.len() && !matches!(bytes[*idx], b',' | b'}' | b']') {
                    *idx += 1;
                }
            }
        }
        Ok(())
    };

    skip_ws(&mut i);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected object"));
    }
    i += 1;

    let mut map = HashMap::new();
    loop {
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let key = parse_str(&mut i)?;
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "expected ':'"));
        }
        i += 1;

        if key == "__metadata__" {
            skip_value(&mut i)?;
        } else {
            skip_ws(&mut i);
            if i >= bytes.len() || bytes[i] != b'{' {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "expected tensor obj"));
            }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut data_start = 0u64;
            let mut data_end = 0u64;
            loop {
                skip_ws(&mut i);
                if i >= bytes.len() || bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let field = parse_str(&mut i)?;
                skip_ws(&mut i);
                i += 1; // ':'
                match field.as_str() {
                    "dtype" => dtype = parse_str(&mut i)?,
                    "shape" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        loop {
                            skip_ws(&mut i);
                            if i >= bytes.len() || bytes[i] == b']' {
                                i += 1;
                                break;
                            }
                            shape.push(parse_u64(&mut i)? as usize);
                            skip_ws(&mut i);
                            if i < bytes.len() && bytes[i] == b',' {
                                i += 1;
                            }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        i += 1; // '['
                        data_start = parse_u64(&mut i)?;
                        skip_ws(&mut i);
                        if i < bytes.len() && bytes[i] == b',' {
                            i += 1;
                        }
                        data_end = parse_u64(&mut i)?;
                        skip_ws(&mut i);
                        if i < bytes.len() && bytes[i] == b']' {
                            i += 1;
                        }
                    }
                    _ => skip_value(&mut i)?,
                }
                skip_ws(&mut i);
                if i < bytes.len() && bytes[i] == b',' {
                    i += 1;
                }
            }
            map.insert(
                key,
                TensorDesc {
                    dtype,
                    shape,
                    data_start,
                    data_end,
                },
            );
        }

        skip_ws(&mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(map)
}
