//! The keyword tokenizer, a line-for-line port of `docqa/bm25.py`.
//!
//! It has to produce exactly the tokens the Python side produces, or the
//! keyword ranks shown here would not be the ranks docqa computes. The
//! parity tests in `tests/parity.rs` check that against docqa's own output.
//!
//! What it does beyond splitting on spaces:
//!   - part and document numbers stay whole ("sb-2025-03") and are also
//!     indexed by their pieces
//!   - "t-14" also becomes "t14"
//!   - with `ocr` on (documents, not queries), a digit between letters is
//!     treated as a likely OCR mistake and the corrected word is added too
//!   - a trailing plural s is dropped

use std::collections::BTreeSet;

pub const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "how", "i", "if",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "then", "there", "these", "this", "to",
    "was", "what", "when", "where", "which", "who", "will", "with", "you", "your", "do", "does", "can",
    "should", "must", "we", "our", "any", "all", "per", "not",
];

fn is_word_char(c: char) -> bool {
    c.is_ascii_lowercase() || c.is_ascii_digit()
}

fn is_separator(c: char) -> bool {
    matches!(c, '-' | '.' | '/')
}

/// Matches of `[a-z0-9]+(?:[-./][a-z0-9]+)*` in the lowercased text.
fn raw_tokens(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.to_lowercase().replace('·', " ").chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !is_word_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_word_char(chars[i]) {
            i += 1;
        }
        while i + 1 < chars.len() && is_separator(chars[i]) && is_word_char(chars[i + 1]) {
            i += 1;
            while i < chars.len() && is_word_char(chars[i]) {
                i += 1;
            }
        }
        out.push(chars[start..i].iter().collect());
    }
    out
}

fn all_letters(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_lowercase())
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn all_alnum(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_word_char)
}

/// What OCR may have meant by a digit. `one` is what a 1 becomes: l or i.
fn as_letter(c: char, one: char) -> char {
    match c {
        '0' => 'o',
        '1' => one,
        '5' => 's',
        '8' => 'b',
        other => other,
    }
}

/// Replaces each run of 0, 1, 5, 8 that sits directly between two letters.
fn fix_between_letters(token: &str, one: char) -> String {
    let chars: Vec<char> = token.chars().collect();
    let mut out = chars.clone();
    let mut i = 0;
    while i < chars.len() {
        if !matches!(chars[i], '0' | '1' | '5' | '8') {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && matches!(chars[i], '0' | '1' | '5' | '8') {
            i += 1;
        }
        let letter_before = start > 0 && chars[start - 1].is_ascii_lowercase();
        let letter_after = i < chars.len() && chars[i].is_ascii_lowercase();
        if letter_before && letter_after {
            for slot in &mut out[start..i] {
                *slot = as_letter(*slot, one);
            }
        }
    }
    out.into_iter().collect()
}

/// Other words this token may have been before OCR got to it.
pub fn ocr_variants(token: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if all_alnum(token) && !all_letters(token) && !all_digits(token) {
        for one in ['l', 'i'] {
            out.insert(fix_between_letters(token, one));
            // Two or more letters then a final 0 or 1: "oi1" -> "oil".
            let (head, last) = token.split_at(token.len() - 1);
            if head.len() >= 2 && all_letters(head) && (last == "0" || last == "1") {
                let fixed = as_letter(last.chars().next().unwrap(), one);
                out.insert(format!("{head}{fixed}"));
            }
        }
    }
    if all_letters(token) && token.contains("rn") && token.len() > 5 {
        out.insert(token.replace("rn", "m")); // "recornmended": m read as rn
    }
    out.remove(token);
    out
}

pub fn stem(token: &str) -> String {
    if token.len() > 3 && token.ends_with('s') && !token.ends_with("ss") && all_letters(&token[..token.len() - 1]) {
        token[..token.len() - 1].to_string()
    } else {
        token.to_string()
    }
}

/// Tokens for indexing (`ocr = true`) or for a query (`ocr = false`).
pub fn tokenize(text: &str, ocr: bool) -> Vec<String> {
    let mut out = Vec::new();
    for raw in raw_tokens(text) {
        let mut forms: BTreeSet<String> = BTreeSet::new();
        forms.insert(raw.clone());
        if raw.chars().any(is_separator) {
            let pieces: Vec<&str> = raw.split(is_separator).filter(|p| !p.is_empty()).collect();
            forms.extend(pieces.iter().map(|p| p.to_string()));
            if pieces.len() == 2 && pieces[0].len() <= 2 && all_letters(pieces[0]) && all_digits(pieces[1]) {
                forms.insert(pieces.concat()); // t-14 -> t14
            }
        }
        if ocr {
            let found: Vec<String> = forms.iter().flat_map(|form| ocr_variants(form)).collect();
            forms.extend(found);
        }
        for form in forms {
            if !STOPWORDS.contains(&form.as_str()) {
                out.push(stem(&form));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_part_numbers_whole_and_in_pieces() {
        let tokens = tokenize("YB-2210-W", true);
        for expected in ["yb-2210-w", "yb", "2210", "w"] {
            assert!(tokens.contains(&expected.to_string()), "{expected} missing from {tokens:?}");
        }
    }

    #[test]
    fn joins_letter_dash_number() {
        assert!(tokenize("T-14", false).contains(&"t14".to_string()));
    }

    #[test]
    fn repairs_ocr_only_when_indexing() {
        let indexed = tokenize("gearb0x oi1 recornmended", true);
        for expected in ["gearbox", "oil", "recommended", "gearb0x"] {
            assert!(indexed.contains(&expected.to_string()), "{expected} missing from {indexed:?}");
        }
        assert!(!tokenize("gearb0x", false).contains(&"gearbox".to_string()));
    }

    #[test]
    fn drops_stopwords_and_plural_s() {
        assert_eq!(tokenize("the pads of a class", false), vec!["pad", "class"]);
    }
}
