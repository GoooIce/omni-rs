//! Shared text termination types and pure number/CER scoring utilities.

use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Debug)]
pub enum TextEnd {
    Stop(u32),
    Limit,
    Cancelled,
}

pub struct DecodedText {
    pub text: String,
    pub end: TextEnd,
}

fn normalized(text: &str) -> String {
    crate::speech_asr::simplified(text)
        .nfkc()
        .filter(|ch| ch.is_alphanumeric())
        .collect()
}

fn trim_answer_wrappers(mut text: &str) -> &str {
    loop {
        text = text.trim_end_matches(['。', '.', '!', '！']).trim();
        let inner = [
            ('“', '”'),
            ('‘', '’'),
            ('"', '"'),
            ('\'', '\''),
            ('(', ')'),
            ('《', '》'),
        ]
        .into_iter()
        .find_map(|(open, close)| {
            text.strip_prefix(open)
                .and_then(|value| value.strip_suffix(close))
        });
        match inner {
            Some(value) => text = value.trim(),
            None => break,
        }
    }
    text
}

/// Only one integer, optionally with a fixed answer label, is accepted. Free
/// explanations, decimals and conflicting answers are not inferred as correct.
pub(crate) fn answer_number(text: &str) -> Option<u16> {
    // Only map full-width digits and presentation punctuation. General NFKC
    // would turn `1³` or `①③` into `13` and falsely award a different value.
    let normalized: String = text
        .chars()
        .map(|ch| match ch {
            '０'..='９' => char::from_u32(ch as u32 - '０' as u32 + '0' as u32).unwrap(),
            '（' => '(',
            '）' => ')',
            '！' => '!',
            '．' => '.',
            _ => ch,
        })
        .collect();
    let text = trim_answer_wrappers(normalized.trim());
    let text = [
        "答案是",
        "答案为",
        "答案為",
        "结果是",
        "结果为",
        "結果是",
        "結果為",
    ]
    .into_iter()
    .find_map(|label| text.strip_prefix(label))
    .map(trim_answer_wrappers)
    .unwrap_or(text);
    if !text.is_empty() && text.chars().all(|ch| ch.is_ascii_digit()) {
        return text.parse::<u16>().ok().filter(|value| *value <= 100);
    }
    let digit = |ch| match ch {
        '零' | '〇' => Some(0),
        '一' | '壹' => Some(1),
        '二' | '两' | '兩' | '贰' | '貳' => Some(2),
        '三' | '叁' | '參' => Some(3),
        '四' | '肆' => Some(4),
        '五' | '伍' => Some(5),
        '六' | '陆' | '陸' => Some(6),
        '七' | '柒' => Some(7),
        '八' | '捌' => Some(8),
        '九' | '玖' => Some(9),
        _ => None,
    };
    let is_ten = |ch| ch == '十' || ch == '拾';
    let chars: Vec<_> = text.chars().collect();
    match chars.as_slice() {
        [ch] if is_ten(*ch) => Some(10),
        [ch] => digit(*ch),
        [one, hundred] if digit(*one) == Some(1) && matches!(hundred, '百' | '佰') => Some(100),
        [ten, ones] if is_ten(*ten) => digit(*ones)
            .filter(|value| *value > 0)
            .map(|value| 10 + value),
        [tens, ten] if is_ten(*ten) => digit(*tens)
            .filter(|value| *value > 0)
            .map(|value| value * 10),
        [tens, ten, ones] if is_ten(*ten) => {
            let tens = digit(*tens).filter(|value| *value > 0)?;
            let ones = digit(*ones).filter(|value| *value > 0)?;
            Some(tens * 10 + ones)
        }
        _ => None,
    }
}

/// Deliberately conservative: literal numeral mention check for silence controls.
pub(crate) fn mentions_number(text: &str) -> bool {
    if text.chars().any(|ch| {
        ch.is_numeric()
            || "零〇一二两兩三四五六七八九十百千万亿萬億兆壹贰貳叁參肆伍陆陸柒捌玖拾佰仟廿卅卌幺"
                .contains(ch)
    }) {
        return true;
    }
    const WORDS: &[&str] = &[
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "billion",
        "trillion",
    ];
    let normalized: String = text.nfkc().collect();
    normalized
        .split(|ch: char| !ch.is_ascii_alphabetic())
        .any(|word| WORDS.iter().any(|number| word.eq_ignore_ascii_case(number)))
}

fn character_errors(reference: &str, observed: &str) -> Result<(usize, usize), String> {
    let reference: Vec<char> = normalized(reference).chars().collect();
    let observed: Vec<char> = normalized(observed).chars().collect();
    if reference.is_empty() {
        return Err("empty CER reference".into());
    }
    let mut previous: Vec<usize> = (0..=observed.len()).collect();
    for (i, expected) in reference.iter().enumerate() {
        let mut current = vec![i + 1];
        for (j, actual) in observed.iter().enumerate() {
            current.push(
                (previous[j + 1] + 1)
                    .min(current[j] + 1)
                    .min(previous[j] + usize::from(expected != actual)),
            );
        }
        previous = current;
    }
    Ok((previous[observed.len()], reference.len()))
}

/// Character error rate against the independently calculated answer text.
pub fn character_error_rate(reference: &str, observed: &str) -> Result<f64, String> {
    let (errors, length) = character_errors(reference, observed)?;
    Ok(errors as f64 / length as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_arabic_and_chinese_integers_and_rejects_explanations() {
        assert_eq!(answer_number("13"), Some(13));
        assert_eq!(answer_number("１６。"), Some(16));
        assert_eq!(answer_number("答案是「十三」"), None);
        assert_eq!(answer_number("答案是“十三”。"), Some(13));
        assert_eq!(answer_number("十"), Some(10));
        assert_eq!(answer_number("一百"), Some(100));
        assert_eq!(answer_number("101"), None);
        assert_eq!(answer_number("1³"), None);
        assert_eq!(answer_number("①③"), None);
    }

    #[test]
    fn detects_numeral_mentions_and_computes_cer() {
        assert!(mentions_number("十三"));
        assert!(mentions_number("answer is twenty"));
        assert!(!mentions_number("不知道"));
        assert_eq!(character_error_rate("你好，世界", "你好世界").unwrap(), 0.0);
        assert!((character_error_rate("十三", "十四").unwrap() - 0.5).abs() < 1e-12);
    }
}
