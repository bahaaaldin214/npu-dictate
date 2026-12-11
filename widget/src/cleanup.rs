//! Rule-based tidying of a transcript, applied before it reaches the clipboard:
//! spoken fillers go, stammered repeats collapse, and the user's word list fixes
//! words the recogniser keeps getting wrong. No model involved; see docs/CLEANUP.md
//! for the planned model stage that follows this one.

use std::path::PathBuf;

const FILLERS: &[&str] = &["um", "uh", "uhm", "umm", "uhh", "erm", "er", "hmm", "mm", "mhm"];
/// Doubled words that are ordinary English and must be left alone.
const LEGIT_DOUBLES: &[&str] = &["that", "had", "is", "do", "very", "really", "so", "no", "bye", "ha"];

/// One correction: `wrong` (matched ignoring case, on word boundaries) becomes `right`.
#[derive(Debug, Clone, PartialEq)]
pub struct Fix {
    pub wrong: String,
    pub right: String,
}

/// `~/.config/npu-dictate/words.txt` (or under `$XDG_CONFIG_HOME`).
pub fn words_path() -> PathBuf {
    let base = std::env::var("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config"));
    base.join("npu-dictate").join("words.txt")
}

/// Reads a word list: one `wrong => right` per line; `#` starts a comment.
/// Longer phrases come first so they win over their own prefixes.
pub fn parse_words(text: &str) -> Vec<Fix> {
    let mut fixes: Vec<Fix> = text
        .lines()
        .filter_map(|line| {
            let line = line.split('#').next()?.trim();
            let (wrong, right) = line.split_once("=>")?;
            let (wrong, right) = (wrong.trim(), right.trim());
            (!wrong.is_empty()).then(|| Fix { wrong: wrong.to_ascii_lowercase(), right: right.to_string() })
        })
        .collect();
    fixes.sort_by(|a, b| b.wrong.len().cmp(&a.wrong.len()));
    fixes
}

pub fn load_words() -> Vec<Fix> {
    std::fs::read_to_string(words_path()).map(|t| parse_words(&t)).unwrap_or_default()
}

/// The whole rule stage. `NPU_DICTATE_RAW=1` turns it off.
pub fn tidy(text: &str, fixes: &[Fix]) -> String {
    if std::env::var_os("NPU_DICTATE_RAW").is_some() {
        return text.to_string();
    }
    apply_words(&collapse_repeats(&drop_fillers(text)), fixes)
}

/// A token without surrounding punctuation, lower-cased.
fn core(token: &str) -> String {
    token.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_lowercase()
}

fn ends_sentence(token: &str) -> bool {
    token.ends_with(['.', '!', '?'])
}

fn capitalise(token: &str) -> String {
    let mut chars = token.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

fn drop_fillers(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    // True when the next kept word starts a sentence whose first word was a filler.
    let mut promote = false;
    for token in text.split_whitespace() {
        if FILLERS.contains(&core(token).as_str()) {
            let starts = out.last().map(|p| ends_sentence(p)).unwrap_or(true);
            if ends_sentence(token) {
                // "… the bottom. Um. Anyway" / "so, uh. Then": keep the full stop.
                if let Some(prev) = out.last_mut() {
                    if !ends_sentence(prev) {
                        let trimmed = prev.trim_end_matches([',', ';', ':']).to_string();
                        *prev = format!("{trimmed}{}", token.chars().last().unwrap());
                    }
                }
                promote = false;
            } else if starts {
                promote = true;
            }
            continue;
        }
        out.push(if promote { capitalise(token) } else { token.to_string() });
        promote = false;
    }
    out.join(" ")
}

/// Collapses "the the" and "I clicked I clicked" (one- and two-word stammers).
fn collapse_repeats(text: &str) -> String {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let plain = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_alphabetic() || c == '\'');
    let mut out: Vec<String> = Vec::new();
    // The later copy carries the punctuation, the earlier one the capital letter.
    let merge = |earlier: &str, later: &str| if earlier.chars().next().is_some_and(char::is_uppercase) { capitalise(later) } else { later.to_string() };
    for token in tokens {
        let word = core(token);
        let n = out.len();
        // one word: previous token is the same bare word
        if n >= 1 && plain(&out[n - 1]) && core(&out[n - 1]) == word && !word.is_empty() && !LEGIT_DOUBLES.contains(&word.as_str()) {
            out[n - 1] = merge(&out[n - 1], token);
            continue;
        }
        // two words: "a b a b" -> "a b"
        if n >= 3 && plain(&out[n - 3]) && plain(&out[n - 2]) && plain(&out[n - 1]) && core(&out[n - 3]) == core(&out[n - 1]) && core(&out[n - 2]) == word && !word.is_empty() {
            out.pop();
            out[n - 2] = merge(&out[n - 2], token);
            continue;
        }
        out.push(token.to_string());
    }
    out.join(" ")
}

fn apply_words(text: &str, fixes: &[Fix]) -> String {
    let mut text = text.to_string();
    for fix in fixes {
        let lower = text.to_ascii_lowercase(); // same byte offsets as `text`
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        while let Some(found) = lower[at..].find(&fix.wrong) {
            let (start, end) = (at + found, at + found + fix.wrong.len());
            let before = text[..start].chars().next_back().map(|c| c.is_alphanumeric()).unwrap_or(false);
            let after = text[end..].chars().next().map(|c| c.is_alphanumeric()).unwrap_or(false);
            if before || after {
                let step = lower[start..].chars().next().map(char::len_utf8).unwrap_or(1);
                out.push_str(&text[at..start + step]);
                at = start + step;
            } else {
                out.push_str(&text[at..start]);
                out.push_str(&fix.right);
                at = end;
            }
        }
        out.push_str(&text[at..]);
        text = out;
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fillers_go_and_sentences_stay_whole() {
        assert_eq!(drop_fillers("that's my screen, uh, and then"), "that's my screen, and then");
        assert_eq!(drop_fillers("at the bottom. Um anyways, fine"), "at the bottom. Anyways, fine");
        assert_eq!(drop_fillers("Um so far so good"), "So far so good");
        assert_eq!(drop_fillers("so far, um. Then more"), "so far. Then more");
        assert_eq!(drop_fillers("the umbrella is uhuru"), "the umbrella is uhuru");
    }

    #[test]
    fn stammers_collapse() {
        assert_eq!(collapse_repeats("when I started the the widget"), "when I started the widget");
        assert_eq!(collapse_repeats("then I clicked I clicked on it"), "then I clicked on it");
        assert_eq!(collapse_repeats("cool cool cool. Next"), "cool. Next");
        assert_eq!(collapse_repeats("I said that that was fine"), "I said that that was fine");
        assert_eq!(collapse_repeats("test 1 2 2 3 and done. Done with it"), "test 1 2 2 3 and done. Done with it");
    }

    #[test]
    fn word_list_fixes_whole_phrases_only() {
        let fixes = parse_words("# mine\nGP paste => GPaste\ngp pay => GPaste\norca=>Orca # app\nbroken line\n");
        assert_eq!(fixes.len(), 3);
        assert_eq!(apply_words("separate GP paste history, gp pay storage", &fixes), "separate GPaste history, GPaste storage");
        assert_eq!(apply_words("close orca. Orcas swim", &fixes), "close Orca. Orcas swim");
    }

    #[test]
    fn whole_stage() {
        let fixes = parse_words("gp paste => GPaste");
        assert_eq!(tidy("clean up my uh my cutoffs. Um the the GP paste one", &fixes), "clean up my cutoffs. The GPaste one");
    }
}
