//! Weight quantisation recipe rules and glob matching (`core/format/recipe.{h,cpp}`).

use std::ffi::CStr;
use std::os::raw::c_char;

/// A single rule mapping a weight-name glob pattern to a quantiser and options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeRule {
    pub pattern: String,
    pub quantizer: String,
    /// Options in the order written, with `$NAME`/`${NAME}` expanded at parse time.
    pub options: Vec<(String, String)>,
    /// Origin tag (`"file:12"` or `"--quant"`).
    pub origin: String,
}

impl RecipeRule {
    /// Canonical option string (`key=value`, comma-separated, sorted by key).
    pub fn options_text(&self) -> String {
        let mut sorted = self.options.clone();
        sorted.sort();
        let mut out = String::new();
        for (i, (k, v)) in sorted.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push('=');
            out.push_str(v);
        }
        out
    }
}

/// Iterative glob matcher over bytes: `*` matches any run (including `.`), `?` one byte.
pub fn recipe_glob_bytes(pattern: &[u8], name: &[u8]) -> bool {
    let mut p = 0usize;
    let mut n = 0usize;
    let mut star: Option<usize> = None;
    let mut retry = 0usize;

    while n < name.len() {
        if p < pattern.len() && pattern[p] == b'*' {
            star = Some(p);
            p += 1;
            retry = n;
            continue;
        }
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == name[n]) {
            p += 1;
            n += 1;
            continue;
        }
        if let Some(s) = star {
            p = s + 1;
            retry += 1;
            n = retry;
        } else {
            return false;
        }
    }
    while p < pattern.len() && pattern[p] == b'*' {
        p += 1;
    }
    p == pattern.len()
}

/// Does `name` match glob `pattern`?
pub fn recipe_glob(pattern: &str, name: &str) -> bool {
    recipe_glob_bytes(pattern.as_bytes(), name.as_bytes())
}

/// C ABI wrapper for [`recipe_glob`]. Returns `false` if either pointer is null.
///
/// # Safety
/// Non-null pointers must reference valid NUL-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn rad_rust_recipe_glob(
    pattern: *const c_char,
    name: *const c_char,
) -> bool {
    if pattern.is_null() || name.is_null() {
        return false;
    }
    let p = CStr::from_ptr(pattern).to_bytes();
    let n = CStr::from_ptr(name).to_bytes();
    recipe_glob_bytes(p, n)
}

fn expand_env(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'$' {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let mut b = i + 1;
        let braced = b < bytes.len() && bytes[b] == b'{';
        let e = if braced {
            b += 1;
            match input[b..].find('}') {
                Some(rel) => b + rel,
                None => return Err(format!("an unclosed ${{ in '{input}'")),
            }
        } else {
            let mut end = b;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            end
        };
        let name = &input[b..e];
        if name.is_empty() {
            return Err(format!("a bare $ in '{input}'"));
        }
        let val = std::env::var(name).map_err(|_| format!("${name} is not set"))?;
        out.push_str(&val);
        i = if braced { e + 1 } else { e };
    }
    Ok(out)
}

fn add_option(rule: &mut RecipeRule, kv: &str) -> Result<(), String> {
    let eq = match kv.find('=') {
        Some(pos) if pos > 0 => pos,
        _ => return Err(format!("'{kv}' is not key=value")),
    };
    let key = &kv[..eq];
    let val = expand_env(&kv[eq + 1..])?;
    if rule.options.iter().any(|(k, _)| k == key) {
        return Err(format!("option '{key}' given twice"));
    }
    rule.options.push((key.to_string(), val));
    Ok(())
}

/// Ordered list of quantisation rules. First matching rule wins.
#[derive(Debug, Clone, Default)]
pub struct Recipe {
    rules: Vec<RecipeRule>,
}

impl Recipe {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends rules parsed from recipe file text.
    pub fn add_text(&mut self, text: &str, origin: &str) -> Result<(), String> {
        for (idx, raw_line) in text.split('\n').enumerate() {
            let lineno = idx + 1;
            let line = match raw_line.find('#') {
                Some(h) => &raw_line[..h],
                None => raw_line,
            };
            let words: Vec<&str> = line.split_ascii_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            let where_str = format!("{origin}:{lineno}");
            if words.len() < 2 {
                return Err(format!(
                    "{where_str}: a rule is PATTERN QUANTISER [key=value ...]"
                ));
            }
            let mut rule = RecipeRule {
                pattern: words[0].to_string(),
                quantizer: words[1].to_string(),
                options: Vec::new(),
                origin: where_str.clone(),
            };
            for &opt in &words[2..] {
                add_option(&mut rule, opt).map_err(|w| format!("{where_str}: {w}"))?;
            }
            self.rules.push(rule);
        }
        Ok(())
    }

    /// Appends one rule in CLI spelling: `PATTERN=QUANTISER[:key=value,...]`.
    pub fn add_flag(&mut self, spec: &str) -> Result<(), String> {
        let eq = match spec.find('=') {
            Some(pos) if pos > 0 => pos,
            _ => {
                return Err(format!(
                    "--quant '{spec}': PATTERN=QUANTISER[:key=value,...]"
                ));
            }
        };
        let pattern = &spec[..eq];
        let rest = &spec[eq + 1..];
        let (quantizer, opts) = match rest.find(':') {
            Some(colon) => (&rest[..colon], Some(&rest[colon + 1..])),
            None => (rest, None),
        };
        if quantizer.is_empty() {
            return Err(format!("--quant '{spec}' names no quantiser"));
        }
        let mut rule = RecipeRule {
            pattern: pattern.to_string(),
            quantizer: quantizer.to_string(),
            options: Vec::new(),
            origin: "--quant".to_string(),
        };
        if let Some(opts_str) = opts {
            for part in opts_str.split(',') {
                if !part.is_empty() {
                    add_option(&mut rule, part)
                        .map_err(|w| format!("--quant '{spec}': {w}"))?;
                }
            }
        }
        self.rules.push(rule);
        Ok(())
    }

    /// Returns the first rule matching `name`.
    pub fn match_rule(&self, name: &str) -> Option<&RecipeRule> {
        self.rules
            .iter()
            .find(|r| recipe_glob(&r.pattern, name))
    }

    pub fn rules(&self) -> &[RecipeRule] {
        &self.rules
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Serialises all rules in file spelling with expanded options.
    pub fn text(&self) -> String {
        let mut s = String::new();
        for r in &self.rules {
            s.push_str(&r.pattern);
            s.push(' ');
            s.push_str(&r.quantizer);
            for (k, v) in &r.options {
                s.push(' ');
                s.push_str(k);
                s.push('=');
                s.push_str(v);
            }
            s.push('\n');
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn glob_matches_cpp_behavior() {
        assert!(recipe_glob("*", "blk.0.attn_q.weight"));
        assert!(recipe_glob("blk.*.weight", "blk.12.ffn_down.weight"));
        assert!(!recipe_glob("blk.?.weight", "blk.12.weight"));
        assert!(recipe_glob("blk.?.weight", "blk.5.weight"));
        assert!(recipe_glob("a*b*c", "axxxbyyyc"));
        assert!(recipe_glob("***", ""));
        assert!(!recipe_glob("abc", "ab"));
        assert!(!recipe_glob("ab", "abc"));

        let p = CString::new("layers.*.mlp.*").unwrap();
        let n1 = CString::new("layers.42.mlp.gate_proj.weight").unwrap();
        let n2 = CString::new("layers.42.attn.q_proj.weight").unwrap();
        unsafe {
            assert!(rad_rust_recipe_glob(p.as_ptr(), n1.as_ptr()));
            assert!(!rad_rust_recipe_glob(p.as_ptr(), n2.as_ptr()));
            assert!(!rad_rust_recipe_glob(std::ptr::null(), n1.as_ptr()));
        }
    }

    #[test]
    fn recipe_parse_env_and_match() {
        std::env::set_var("RAD_TEST_RECIPE_OPT", "128");
        let mut rec = Recipe::new();
        rec.add_text(
            "# header comment\n\
             blk.*.attn_* q4_0 group=${RAD_TEST_RECIPE_OPT} mode=fast # inline\n\
             * bf16\n",
            "test.recipe",
        )
        .unwrap();
        rec.add_flag("lm_head=f16:z=2,a=1").unwrap();

        let r0 = rec.match_rule("blk.3.attn_q.weight").unwrap();
        assert_eq!(r0.quantizer, "q4_0");
        assert_eq!(r0.options_text(), "group=128,mode=fast");

        let r1 = rec.match_rule("lm_head").unwrap();
        assert_eq!(r1.quantizer, "bf16"); // first match wins (* matched before lm_head)

        let mut rec2 = Recipe::new();
        rec2.add_flag("lm_head=f16:z=2,a=$RAD_TEST_RECIPE_OPT").unwrap();
        let m = rec2.match_rule("lm_head").unwrap();
        assert_eq!(m.options_text(), "a=128,z=2");
        assert_eq!(rec2.text(), "lm_head f16 z=2 a=128\n");

        // Unset env var must fail.
        assert!(rec2.add_flag("x=q4:p=$DEFINITELY_UNSET_RAD_VAR_XYZ").is_err());
        // Duplicate option must fail.
        assert!(rec2.add_flag("x=q4:a=1,a=2").is_err());
    }
}
