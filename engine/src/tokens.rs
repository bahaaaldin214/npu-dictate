//! Whisper's byte-level BPE vocabulary: token ids back to text.
use std::collections::HashMap;

pub const EOT: u32 = 50257;
pub const SOT: u32 = 50258;
pub const LANG_EN: u32 = 50259;

/// Fixed prompt for English transcription without timestamps. large-v3 models
/// (vocabulary of 51866) have one more language token, which shifts the task tokens by one.
pub fn english_prompt(vocab_size: usize) -> Vec<u32> {
    let shift = if vocab_size >= 51866 { 1 } else { 0 };
    vec![SOT, LANG_EN, 50359 + shift, 50363 + shift]
}

pub struct Vocab {
    pieces: Vec<Vec<u8>>,
}

impl Vocab {
    /// `json` is Hugging Face's `vocab.json` for openai/whisper-*: {"piece": id}.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let map: HashMap<String, u32> = serde_json::from_str(json).map_err(|e| format!("vocab.json: {e}"))?;
        // GPT-2's printable stand-ins for raw bytes
        let mut char_to_byte = HashMap::new();
        let mut extra = 0u32;
        for b in 0u32..256 {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            let c = if printable { b } else { extra += 1; 255 + extra };
            char_to_byte.insert(char::from_u32(c).unwrap(), b as u8);
        }
        let mut pieces = vec![Vec::new(); map.values().max().map_or(0, |m| *m as usize + 1)];
        for (piece, id) in map {
            pieces[id as usize] = piece.chars().filter_map(|c| char_to_byte.get(&c).copied()).collect();
        }
        Ok(Vocab { pieces })
    }

    /// Text for the ordinary tokens in `ids`; special tokens (>= EOT) are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter(|&&i| i < EOT).flat_map(|&i| self.pieces.get(i as usize).cloned().unwrap_or_default()).collect();
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_spaces_specials_and_utf8() {
        // "Ġ" is a leading space; "Ã©" is the two UTF-8 bytes of "é"
        let v = Vocab::from_json(r#"{"Hello":0,"Ġworld":1,"!":2,"ĠcafÃ©":3}"#).unwrap();
        assert_eq!(v.decode(&[SOT, LANG_EN, 0, 1, 2, EOT]), "Hello world!");
        assert_eq!(v.decode(&[0, 3]), "Hello café");
        assert_eq!(v.decode(&[]), "");
        assert_eq!(english_prompt(51865), [50258, 50259, 50359, 50363]);
        assert_eq!(english_prompt(51866), [50258, 50259, 50360, 50364]);
    }
}
