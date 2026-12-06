//! Pre-slice the unoptimized text that llvm-export emits. Every retained
//! definition keeps the transitive closure of its function references, not
//! just direct calls (function pointers in tables and operands count too).
//! Unknown definitions fall back to the existing whole-module partitions.

use super::global_name;
use std::collections::HashMap;

struct Body<'a> {
    name: &'a str,
    start: usize,
    signature_end: usize,
    end: usize,
    refs: Vec<usize>,
}

pub(super) struct Graph<'a> {
    ir: &'a str,
    bodies: Vec<Body<'a>>,
    roots: Vec<usize>,
    retained: Vec<usize>,
}

impl<'a> Graph<'a> {
    pub(super) fn parse(ir: &'a str, public: &[String], kernels: &[String]) -> Option<Self> {
        if ["@\"", "module asm", "blockaddress", "comdat", " alias ", " ifunc "]
            .iter().any(|pattern| ir.contains(pattern))
        {
            return None;
        }
        let mut bodies = Vec::new();
        let mut ids = HashMap::new();
        let mut pos = 0;
        let mut in_function = false;
        for line in ir.split_inclusive('\n') {
            if let Some(sig) = line.strip_prefix("define ") {
                let (ret, rest) = sig.split_once('@')?;
                // Only ordinary llvm-export definitions: no definition-only
                // linkage, visibility, prefixes, personality or debug metadata.
                let basic_type = |word: &str| {
                    matches!(word, "" | "ptx_kernel" | "void" | "ptr" | "float" | "double" | "half" | "x")
                        || word.strip_prefix('i').unwrap_or(word).bytes().all(|b| b.is_ascii_digit())
                };
                if in_function || !ret.split(|c: char| c.is_ascii_whitespace() || "[]{},<>".contains(c)).all(basic_type) {
                    return None;
                }
                let (name, len) = global_name(rest)?;
                let signature = &rest[len..];
                let (_, attrs) = signature.rsplit_once(')')?;
                if !signature.starts_with('(') || signature.contains(['@', '!']) || !line.ends_with(" {\n")
                    || !attrs.split_whitespace().all(|a| matches!(a, "alwaysinline" | "noinline" | "inlinehint" | "{")
                        || a.strip_prefix('#').is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit())))
                    || ids.insert(name, bodies.len()).is_some()
                {
                    return None;
                }
                bodies.push(Body { name, start: pos, signature_end: pos + line.len() - 3, end: 0, refs: Vec::new() });
                in_function = true;
            } else if line.trim_end() == "}" {
                if !in_function { return None; }
                bodies.last_mut()?.end = pos + line.len();
                in_function = false;
            }
            pos += line.len();
        }
        if in_function { return None; }

        let add_refs = |text: &str, dest: &mut Vec<usize>| {
            for part in text.split('@').skip(1) {
                if let Some((name, _)) = global_name(part) && let Some(id) = ids.get(name) {
                    dest.push(*id);
                }
            }
        };
        let mut roots = Vec::new();
        let mut retained: Vec<_> = public.iter().chain(kernels)
            .map(|name| ids[name.as_str()]).collect();
        let mut keep_data = |text: &str| {
            for line in text.lines() {
                // Used lists are filtered with exactly the same `keep` predicate
                // as the function roots. PTX launch annotations are preserved:
                // an omitted body still has a declaration in the output module.
                if line.starts_with("@llvm.used = ") || line.starts_with("@llvm.compiler.used = ") {
                    add_refs(line, &mut retained);
                    continue;
                }
                if is_launch_annotation(line) {
                    continue;
                }
                add_refs(line, &mut roots);
            }
        };
        let mut last = 0;
        for body in &mut bodies {
            keep_data(&ir[last..body.start]);
            let text = &ir[body.start..body.end];
            add_refs(text, &mut body.refs);
            // Assembly can name a function as text, not an IR operand.
            for line in text.lines().filter(|line| line.contains(" asm ")) {
                if line.contains('\\') { return None; }
                body.refs.extend(line.split(|c: char| !c.is_ascii_alphanumeric() && !"_.$-".contains(c))
                    .filter_map(|word| ids.get(word)).copied());
            }
            body.refs.sort_unstable();
            body.refs.dedup();
            last = body.end;
        }
        keep_data(&ir[last..]);
        retained.sort_unstable();
        retained.dedup();
        Some(Self { ir, bodies, roots, retained })
    }

    pub(super) fn slice(&self, keep: &impl Fn(&str) -> bool) -> Option<String> {
        let mut stack = self.roots.clone();
        stack.extend(self.retained.iter().copied().filter(|&id| keep(self.bodies[id].name)));
        let mut live = vec![false; self.bodies.len()];
        while let Some(id) = stack.pop() {
            if !std::mem::replace(&mut live[id], true) {
                stack.extend_from_slice(&self.bodies[id].refs);
            }
        }
        let removed: usize = self.bodies.iter().zip(&live)
            .filter(|(_, needed)| !**needed)
            .map(|(b, _)| b.end - b.signature_end - 2) // `declare` adds a byte and a newline
            .sum();
        let mut out = String::with_capacity(self.ir.len() - removed);
        let mut last = 0;
        for (body, needed) in self.bodies.iter().zip(live) {
            if !needed {
                super::append_with_used_lists(&mut out, &self.ir[last..body.start], keep)?;
                out.push_str("declare");
                out.push_str(&self.ir[body.start + "define".len()..body.signature_end]);
                out.push('\n');
                last = body.end;
            }
        }
        super::append_with_used_lists(&mut out, &self.ir[last..], keep)?;
        Some(out)
    }
}

fn is_launch_annotation(line: &str) -> bool {
    let Some((node, args)) = line.strip_prefix('!').and_then(|s| s.split_once(" = !{ptr @")) else {
        return false;
    };
    let Some((_, len)) = global_name(args) else { return false; };
    let Some((key, value)) = args[len..].strip_prefix(", !\"").and_then(|s| s.split_once("\", i32 ")) else {
        return false;
    };
    node.bytes().all(|b| b.is_ascii_digit())
        && matches!(key, "reqntidx" | "reqntidy" | "reqntidz" | "maxntidx" | "maxntidy" | "maxntidz" | "minctasm" | "maxnreg" | "kernel")
        && value.strip_suffix('}').is_some_and(|v| v.bytes().all(|b| b.is_ascii_digit()))
}
