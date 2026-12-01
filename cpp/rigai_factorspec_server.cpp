// Milestone D / Upgrade 3:
// 5800X CPU Stateful Incremental Rig SSA Masker + FactorSpec Forced-Token Injection
// + Zero-VRAM Static Rig N-gram Cache + Prompt ngram-simple Speculative Decoding
// linked directly against system libllama.so (C=1, Flash Attention, q8_0 KV, prefix reuse).
//
// Zero GPU dynamic lm_head slicing; lazy top-1/top-K SSA verification (<5 us/step average)
// preserving 100% BPE-canonical tokenization (zero TokDrift) and leaving Token-0 CLARIFY
// completely unconstrained.

#include <llama.h>
#include <ggml.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

volatile sig_atomic_t g_stop = 0;
void handle_sig(int) { g_stop = 1; }

// ===========================================================================
// Minimal JSON helpers (fast, zero external deps)
// ===========================================================================

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

bool parse_json_string(const std::string & s, size_t & pos, std::string & out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 > s.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[pos++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                    }
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

void skip_ws(const std::string & s, size_t & pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
}

struct ChatReq {
    std::vector<std::pair<std::string, std::string>> messages;
    int max_tokens = 512;
    float temperature = 0.0f;
};

void skip_json_value(const std::string & s, size_t & pos);

void skip_json_value(const std::string & s, size_t & pos) {
    skip_ws(s, pos);
    if (pos >= s.size()) return;
    char c = s[pos];
    if (c == '"') {
        std::string tmp;
        parse_json_string(s, pos, tmp);
    } else if (c == '{') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return; }
        while (pos < s.size()) {
            skip_ws(s, pos);
            std::string k;
            if (!parse_json_string(s, pos, k)) break;
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ':') ++pos;
            skip_json_value(s, pos);
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; break; }
            break;
        }
    } else if (c == '[') {
        ++pos;
        skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return; }
        while (pos < s.size()) {
            skip_json_value(s, pos);
            skip_ws(s, pos);
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; break; }
            break;
        }
    } else {
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
               s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
            ++pos;
        }
    }
}

bool parse_chat_req(const std::string & body, ChatReq & req) {
    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') return false;
    ++pos;
    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == '}') break;
        std::string key;
        if (!parse_json_string(body, pos, key)) return false;
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') return false;
        ++pos;
        skip_ws(body, pos);
        if (key == "messages" && pos < body.size() && body[pos] == '[') {
            ++pos;
            while (pos < body.size()) {
                skip_ws(body, pos);
                if (pos < body.size() && body[pos] == ']') { ++pos; break; }
                if (body[pos] != '{') { skip_json_value(body, pos); continue; }
                ++pos;
                std::string role, content;
                while (pos < body.size()) {
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == '}') { ++pos; break; }
                    std::string mk;
                    if (!parse_json_string(body, pos, mk)) break;
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ':') ++pos;
                    skip_ws(body, pos);
                    if (mk == "role" && pos < body.size() && body[pos] == '"') {
                        parse_json_string(body, pos, role);
                    } else if (mk == "content" && pos < body.size() && body[pos] == '"') {
                        parse_json_string(body, pos, content);
                    } else {
                        skip_json_value(body, pos);
                    }
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ',') ++pos;
                }
                if (!role.empty()) req.messages.emplace_back(std::move(role), std::move(content));
                skip_ws(body, pos);
                if (pos < body.size() && body[pos] == ',') ++pos;
            }
        } else if (key == "max_tokens") {
            size_t start = pos;
            while (pos < body.size() && (std::isdigit(static_cast<unsigned char>(body[pos])) || body[pos] == '-')) ++pos;
            if (pos > start) req.max_tokens = std::stoi(body.substr(start, pos - start));
        } else if (key == "temperature") {
            size_t start = pos;
            while (pos < body.size() && (std::isdigit(static_cast<unsigned char>(body[pos])) || body[pos] == '.' || body[pos] == '-')) ++pos;
            if (pos > start) req.temperature = std::stof(body.substr(start, pos - start));
        } else {
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') ++pos;
    }
    return !req.messages.empty();
}

// ===========================================================================
// Stateful Incremental Rig SSA Automaton + FactorSpec Forced-Token Injector
// ===========================================================================

enum class OutMode {
    UNDECIDED,
    CLARIFY_PASSIVE,
    RIG_FENCE_HEADER,
    RIG_BODY_ACTIVE,
    RIG_DONE
};

struct RigSpec {
    std::string expected_ret = "i64";
    bool is_pure = false;
    bool no_alloc = false;
    bool is_leaf = false;
    std::unordered_map<std::string, std::string> init_params;  // "%x" -> "i64"
};

RigSpec parse_rig_spec_from_user_prompt(const std::string & prompt) {
    RigSpec spec;
    // Extract ret=... and effects=[...] from "Required signature: ..."
    auto sig_pos = prompt.find("Required signature:");
    if (sig_pos != std::string::npos) {
        auto nl = prompt.find('\n', sig_pos);
        std::string line = prompt.substr(sig_pos, nl == std::string::npos ? std::string::npos : nl - sig_pos);
        auto rpos = line.find("ret=");
        if (rpos != std::string::npos) {
            rpos += 4;
            size_t rend = line.find_first_of(", \r\n", rpos);
            spec.expected_ret = line.substr(rpos, rend == std::string::npos ? std::string::npos : rend - rpos);
        }
        auto epos = line.find("effects=");
        if (epos != std::string::npos) {
            std::string eff = line.substr(epos);
            if (eff.find("pure") != std::string::npos) spec.is_pure = true;
            if (eff.find("no_alloc") != std::string::npos) spec.no_alloc = true;
            if (eff.find("leaf") != std::string::npos) spec.is_leaf = true;
        }
    }
    // Extract parameter names and types from the `fn ...(...)` line after "Target function header (immutable):"
    auto hpos = prompt.find("Target function header (immutable):");
    if (hpos != std::string::npos) {
        auto hline = prompt.find('\n', hpos);
        auto lp = (hline != std::string::npos) ? prompt.find('(', hline) : std::string::npos;
        auto rp = (lp != std::string::npos) ? prompt.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos && rp > lp + 1) {
            std::string plist = prompt.substr(lp + 1, rp - lp - 1);
            size_t i = 0;
            while (i < plist.size()) {
                auto pct = plist.find('%', i);
                if (pct == std::string::npos) break;
                auto col = plist.find(':', pct);
                if (col == std::string::npos) break;
                std::string pname = plist.substr(pct, col - pct);
                while (!pname.empty() && pname.back() == ' ') pname.pop_back();
                size_t ts = col + 1;
                while (ts < plist.size() && plist[ts] == ' ') ++ts;
                size_t te = ts;
                while (te < plist.size() && plist[te] != ',' && plist[te] != ' ' && plist[te] != ')') ++te;
                std::string ptype = plist.substr(ts, te - ts);
                if (!pname.empty() && !ptype.empty()) {
                    spec.init_params[pname] = ptype;
                }
                i = te;
            }
        }
    }
    return spec;
}

inline bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool is_valid_rig_type(const std::string & t) {
    return t == "i64" || t == "i32" || t == "bool" || t == "ptr" ||
           t == "f32" || t == "f64" || t == "f32x4" || t == "f32x8" || t == "void";
}

// Determine expected operand type for known Rig ops at operand index `arg_idx` (0-based).
// Returns empty string if unconstrained / polymorphic / unknown op.
std::string expected_operand_type(const std::string & op, int arg_idx) {
    if (op == "ptradd.ptr") return (arg_idx == 0) ? "ptr" : (arg_idx == 1 ? "i64" : "");
    if (op == "load8.i64" || op == "load16.i64" || op == "load32.i64") return (arg_idx == 0) ? "ptr" : "";
    if (op == "store8.i64" || op == "store16.i64" || op == "store32.i64") return (arg_idx == 0) ? "ptr" : (arg_idx == 1 ? "i64" : "");
    if (op.rfind("load.", 0) == 0 || op.rfind("loadu.", 0) == 0) return (arg_idx == 0) ? "ptr" : "";
    if (op.rfind("store.", 0) == 0 || op.rfind("storeu.", 0) == 0) {
        if (arg_idx == 0) return "ptr";
        auto dot = op.find('.');
        return (arg_idx == 1 && dot != std::string::npos) ? op.substr(dot + 1) : "";
    }
    if (op.rfind("select.", 0) == 0) {
        if (arg_idx == 0) return "bool";
        auto dot = op.find('.');
        return (dot != std::string::npos) ? op.substr(dot + 1) : "";
    }
    if (op == "splat.f32x4" || op == "splat.f32x8") return (arg_idx == 0) ? "f32" : "";
    if (op == "extract.f32") return (arg_idx == 0) ? "f32x4" : (arg_idx == 1 ? "i64" : "");
    if (op == "insert.f32x4") return (arg_idx == 0) ? "f32x4" : (arg_idx == 1 ? "f32" : (arg_idx == 2 ? "i64" : ""));
    if (op == "dot3.f32" || op == "dot4.f32" || op == "length3.f32" || op == "normalize3.f32x4" || op == "cross3.f32x4") {
        return "f32x4";
    }
    if (op == "sext.i64") return (arg_idx == 0) ? "i32" : "";
    if (op == "trunc.i32") return (arg_idx == 0) ? "i64" : "";
    if (op == "fpext.f64") return (arg_idx == 0) ? "f32" : "";
    if (op == "fptrunc.f32") return (arg_idx == 0) ? "f64" : "";
    if (op == "global_id") return (arg_idx == 0) ? "i64" : "";
    // Standard typed binops/cmps/unary: <name>.<type>
    auto dot = op.find('.');
    if (dot != std::string::npos) {
        std::string base = op.substr(0, dot);
        std::string ty = op.substr(dot + 1);
        if (base == "add" || base == "sub" || base == "mul" || base == "div" || base == "rem" ||
            base == "udiv" || base == "urem" || base == "and" || base == "or" || base == "xor" ||
            base == "shl" || base == "shr" || base == "sar" || base == "eq" || base == "ne" ||
            base == "lt" || base == "le" || base == "gt" || base == "ge" || base == "ult" ||
            base == "ule" || base == "ugt" || base == "uge" || base == "fma" || base == "min" ||
            base == "max" || base == "abs" || base == "sqrt" || base == "floor" || base == "ceil" ||
            base == "round" || base == "popcnt" || base == "tzcnt" || base == "lzcnt" || base == "bswap") {
            if (is_valid_rig_type(ty)) return ty;
        }
    }
    return "";
}

struct RigSsaState {
    RigSpec spec;
    OutMode mode = OutMode::UNDECIDED;
    std::string prefix_buf;
    std::string cur_line;
    bool in_block = false;
    bool block_terminated = false;
    int block_inst_count = 0;
    std::unordered_map<std::string, std::string> defined_vals;  // "%v" -> "i64"

    void reset(const RigSpec & sp) {
        spec = sp;
        mode = OutMode::UNDECIDED;
        prefix_buf.clear();
        cur_line.clear();
        in_block = false;
        block_terminated = false;
        block_inst_count = 0;
        defined_vals = sp.init_params;
    }

    // Parse a completed Rig body line and update SSA state.
    void commit_line(const std::string & ln) {
        if (ln.empty()) return;
        if (ln == "```" || ln.rfind("```", 0) == 0) {
            mode = OutMode::RIG_DONE;
            return;
        }
        // Block header at col 0: `label:` or `label(%p: T, ...):`
        if (ln[0] != ' ') {
            in_block = true;
            block_terminated = false;
            block_inst_count = 0;
            auto lp = ln.find('(');
            auto rp = ln.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
                std::string plist = ln.substr(lp + 1, rp - lp - 1);
                size_t i = 0;
                while (i < plist.size()) {
                    auto pct = plist.find('%', i);
                    if (pct == std::string::npos) break;
                    auto col = plist.find(':', pct);
                    if (col == std::string::npos) break;
                    std::string vn = plist.substr(pct, col - pct);
                    while (!vn.empty() && vn.back() == ' ') vn.pop_back();
                    size_t ts = col + 1;
                    while (ts < plist.size() && plist[ts] == ' ') ++ts;
                    size_t te = ts;
                    while (te < plist.size() && plist[te] != ',' && plist[te] != ' ' && plist[te] != ')') ++te;
                    std::string vt = plist.substr(ts, te - ts);
                    if (!vn.empty() && !vt.empty()) defined_vals[vn] = vt;
                    i = te;
                }
            }
            return;
        }
        // Instruction line (starts with "  ")
        size_t s = 0;
        while (s < ln.size() && ln[s] == ' ') ++s;
        std::string trimmed = ln.substr(s);
        if (trimmed.empty()) return;
        ++block_inst_count;
        if (trimmed == "ret" || trimmed.rfind("ret ", 0) == 0 || trimmed.rfind("br ", 0) == 0) {
            block_terminated = true;
            return;
        }
        // Assignment `%v: T = ...`
        if (trimmed[0] == '%') {
            auto col = trimmed.find(':');
            auto eq = trimmed.find('=');
            if (col != std::string::npos && eq != std::string::npos && col < eq) {
                std::string vn = trimmed.substr(0, col);
                while (!vn.empty() && vn.back() == ' ') vn.pop_back();
                size_t ts = col + 1;
                while (ts < eq && trimmed[ts] == ' ') ++ts;
                size_t te = ts;
                while (te < eq && trimmed[te] != ' ') ++te;
                std::string vt = trimmed.substr(ts, te - ts);
                if (!vn.empty() && !vt.empty()) defined_vals[vn] = vt;
            }
        }
    }

    // Check if an in-progress or completed Rig line violates any SSA / effect / syntax rule.
    bool validate_line_fragment(const std::string & ln, bool line_complete) const {
        if (ln.empty()) return true;
        // 1. Closing fence check
        if (ln[0] == '`') {
            // Never close ``` if current block is unterminated!
            if (in_block && !block_terminated && block_inst_count > 0) return false;
            return true;
        }
        // 2. Ban comment characters inside Rig body (`;`, `#`, `//`)
        if (ln.find(';') != std::string::npos || ln.find('#') != std::string::npos || ln.find("//") != std::string::npos) {
            return false;
        }
        // 3. New block header at col 0: previous block must be terminated!
        if (ln[0] != ' ') {
            if (in_block && !block_terminated && block_inst_count > 0) return false;
            return true;
        }
        size_t s = 0;
        while (s < ln.size() && ln[s] == ' ') ++s;
        std::string t = ln.substr(s);
        if (t.empty()) return true;

        // 4. Nonexistent integer ops that models hallucinate from LLVM/Rust
        static const char * kBannedOps[] = {
            " min.i64", " max.i64", " abs.i64", " neg.i64", " not.bool",
            " min.i32", " max.i32", " abs.i32", " neg.i32",
            " umin.i64", " umax.i64", " sdiv.i64", " srem.i64", " icmp.", " phi "
        };
        for (const char * bop : kBannedOps) {
            if (t.find(bop) != std::string::npos) return false;
        }

        // 5. Effects enforcement
        if (spec.is_pure) {
            if (t.rfind("store.", 0) == 0 || t.rfind("storeu.", 0) == 0 ||
                t.rfind("store8.", 0) == 0 || t.rfind("store16.", 0) == 0 || t.rfind("store32.", 0) == 0) {
                return false;
            }
            if (t.find("= alloca ") != std::string::npos) return false;
        }
        if (spec.no_alloc) {
            if (t.find("= alloca ") != std::string::npos) return false;
        }
        if (spec.is_leaf) {
            if (t.rfind("call ", 0) == 0 || t.find("= call ") != std::string::npos) return false;
        }

        // 6. `ret` exact return type enforcement
        if (t == "ret" || t.rfind("ret ", 0) == 0) {
            if (spec.expected_ret == "void") {
                if (t.size() > 3 && t[3] == ' ') return false;  // void fn must use bare `ret`
            } else {
                if (line_complete && t == "ret") return false;  // non-void fn must return a value
                if (t.size() > 4) {
                    std::string arg = t.substr(4);
                    while (!arg.empty() && arg.back() == ' ') arg.pop_back();
                    if (!arg.empty() && arg[0] == '%' && (line_complete || arg.find(' ') != std::string::npos)) {
                        auto it = defined_vals.find(arg);
                        if (it == defined_vals.end()) return false;
                        if (it->second != spec.expected_ret) return false;
                    }
                }
            }
            return true;
        }

        // 7. Single-assignment check on LHS `%name:`
        if (t[0] == '%') {
            auto col = t.find(':');
            if (col != std::string::npos) {
                std::string lhs = t.substr(0, col);
                while (!lhs.empty() && lhs.back() == ' ') lhs.pop_back();
                if (defined_vals.find(lhs) != defined_vals.end()) {
                    return false;  // Prevents `redefined_value`!
                }
            }
        }

        // 8. RHS defined-operand + type checking (for `= <op> ...`, `store* ...`, `br ...`)
        std::string op_name;
        std::string rhs_args;
        if (t.rfind("br ", 0) == 0) {
            // Check conditional branch predicate if followed by ','
            auto comma = t.find(',');
            if (comma != std::string::npos) {
                std::string cond = t.substr(3, comma - 3);
                while (!cond.empty() && cond.back() == ' ') cond.pop_back();
                if (!cond.empty() && cond[0] == '%') {
                    auto it = defined_vals.find(cond);
                    if (it == defined_vals.end() || it->second != "bool") return false;
                }
            }
            // Also check any completed %val inside block argument lists `(...)`
            size_t i = 3;
            while (i < t.size()) {
                if (t[i] == '%') {
                    size_t j = i + 1;
                    while (j < t.size() && is_ident_char(t[j])) ++j;
                    bool delim = (j < t.size()) || line_complete;
                    if (delim && j > i + 1) {
                        std::string v = t.substr(i, j - i);
                        if (defined_vals.find(v) == defined_vals.end()) return false;
                    }
                    i = j;
                } else {
                    ++i;
                }
            }
            return true;
        }

        size_t op_start = std::string::npos;
        if (t[0] == '%') {
            auto eq = t.find("= ");
            if (eq != std::string::npos) op_start = eq + 2;
        } else if (t.rfind("store", 0) == 0) {
            op_start = 0;
        }
        if (op_start != std::string::npos && op_start < t.size()) {
            size_t sp = t.find(' ', op_start);
            if (sp != std::string::npos) {
                op_name = t.substr(op_start, sp - op_start);
                rhs_args = t.substr(sp + 1);
                if (op_name == "call") return true;  // call args checked via call signature
                int arg_idx = 0;
                size_t i = 0;
                while (i < rhs_args.size()) {
                    while (i < rhs_args.size() && (rhs_args[i] == ' ' || rhs_args[i] == ',')) {
                        if (rhs_args[i] == ',') ++arg_idx;
                        ++i;
                    }
                    if (i >= rhs_args.size()) break;
                    if (rhs_args[i] == '%') {
                        size_t j = i + 1;
                        while (j < rhs_args.size() && is_ident_char(rhs_args[j])) ++j;
                        bool completed = (j < rhs_args.size()) || line_complete;
                        if (completed && j > i + 1) {
                            std::string v = rhs_args.substr(i, j - i);
                            auto it = defined_vals.find(v);
                            if (it == defined_vals.end()) return false;  // Prevents `undef_value`!
                            std::string exp_t = expected_operand_type(op_name, arg_idx);
                            if (!exp_t.empty() && it->second != exp_t) return false;  // Prevents `type_mismatch`!
                        }
                        i = j;
                    } else {
                        while (i < rhs_args.size() && rhs_args[i] != ',' && rhs_args[i] != ' ') ++i;
                    }
                }
            }
        }
        return true;
    }

    // O(1) incremental validity test for appending `piece` without mutating state.
    bool is_piece_allowed(const std::string & piece) const {
        if (mode == OutMode::CLARIFY_PASSIVE || mode == OutMode::UNDECIDED ||
            mode == OutMode::RIG_FENCE_HEADER || mode == OutMode::RIG_DONE) {
            return true;  // Zero interference on Token-0 CLARIFY / fence header!
        }
        // Simulate feeding `piece` over cur_line (handles multi-line BPE tokens cleanly!)
        std::string tmp_line = cur_line;
        bool tmp_in_block = in_block;
        bool tmp_term = block_terminated;
        int tmp_insts = block_inst_count;
        for (char c : piece) {
            if (c == '\r') continue;
            if (c == '\n') {
                // Validate completed line using current state snapshot
                if (!validate_line_fragment(tmp_line, true)) return false;
                if (!tmp_line.empty() && tmp_line[0] == '`') return true;
                if (!tmp_line.empty() && tmp_line[0] != ' ') {
                    tmp_in_block = true;
                    tmp_term = false;
                    tmp_insts = 0;
                } else if (!tmp_line.empty()) {
                    ++tmp_insts;
                    size_t s = 0;
                    while (s < tmp_line.size() && tmp_line[s] == ' ') ++s;
                    std::string tr = tmp_line.substr(s);
                    if (tr == "ret" || tr.rfind("ret ", 0) == 0 || tr.rfind("br ", 0) == 0) tmp_term = true;
                }
                tmp_line.clear();
            } else {
                tmp_line.push_back(c);
            }
        }
        if (!tmp_line.empty()) {
            // Check partial line using updated block-term status if piece crossed a newline
            if (tmp_line[0] == '`' || tmp_line[0] != ' ') {
                if (tmp_in_block && !tmp_term && tmp_insts > 0 && (tmp_line[0] == '`' || tmp_line.find(':') != std::string::npos)) {
                    return false;
                }
            }
            // Only run full fragment check on current line if we didn't cross a newline (else defined_vals may have added a def on prev line)
            if (piece.find('\n') == std::string::npos) {
                if (!validate_line_fragment(tmp_line, false)) return false;
            }
        }
        return true;
    }

    // Advance state permanently by `piece`.
    void feed_piece(const std::string & piece) {
        if (mode == OutMode::CLARIFY_PASSIVE || mode == OutMode::RIG_DONE) return;
        for (char c : piece) {
            if (c == '\r') continue;
            if (mode == OutMode::UNDECIDED) {
                prefix_buf.push_back(c);
                // Strip leading spaces
                size_t p = 0;
                while (p < prefix_buf.size() && (prefix_buf[p] == ' ' || prefix_buf[p] == '\n')) ++p;
                std::string t = prefix_buf.substr(p);
                if (t.rfind("CLARIFY", 0) == 0 || (t.size() >= 1 && t[0] == 'C')) {
                    if (t.size() >= 2 && t.rfind("CL", 0) == 0) mode = OutMode::CLARIFY_PASSIVE;
                } else if (t.rfind("```", 0) == 0) {
                    mode = OutMode::RIG_FENCE_HEADER;
                    if (c == '\n') mode = OutMode::RIG_BODY_ACTIVE;
                } else if (t.rfind("entry:", 0) == 0) {
                    mode = OutMode::RIG_BODY_ACTIVE;
                    cur_line = t;
                }
            } else if (mode == OutMode::RIG_FENCE_HEADER) {
                if (c == '\n') {
                    mode = OutMode::RIG_BODY_ACTIVE;
                    cur_line.clear();
                }
            } else if (mode == OutMode::RIG_BODY_ACTIVE) {
                if (c == '\n') {
                    commit_line(cur_line);
                    cur_line.clear();
                } else {
                    cur_line.push_back(c);
                }
            }
        }
    }

    // FactorSpec Forced-Token Injection: return deterministic forced suffix text when out-degree == 1.
    std::string forced_continuation() const {
        if (mode == OutMode::RIG_FENCE_HEADER) {
            return "rig\nentry:\n";
        }
        if (mode != OutMode::RIG_BODY_ACTIVE) return "";
        // After `  ret` in a `-> void` function, newline is deterministic!
        if (spec.expected_ret == "void" && cur_line == "  ret") {
            return "\n";
        }
        // After `  %name: <valid_type>` (exact canonical type finished, no '=' yet), ` = ` is deterministic!
        if (cur_line.size() >= 8 && cur_line.rfind("  %", 0) == 0 && cur_line.find('=') == std::string::npos) {
            auto col = cur_line.find(": ");
            if (col != std::string::npos) {
                std::string ty = cur_line.substr(col + 2);
                if (ty == "i64" || ty == "i32" || ty == "bool" || ty == "ptr" ||
                    ty == "f32" || ty == "f64" || ty == "f32x4" || ty == "f32x8") {
                    return " = ";
                }
            }
        }
        return "";
    }
};

// ===========================================================================
// Zero-VRAM Static N-gram Cache + Prompt ngram-simple Drafter
// ===========================================================================

struct StaticNgramCache {
    // Chained Markov 4-gram, 3-gram, and 2-gram hash -> (most frequent next token, count)
    // Chaining beats raw slice copying from a single file because each step picks the highest-probability
    // Rig continuation given the sliding window, and lets FactorSpec inject forced tokens mid-draft!
    std::unordered_map<uint64_t, std::pair<llama_token, int>> next4;
    std::unordered_map<uint64_t, std::pair<llama_token, int>> next3;
    std::unordered_map<uint64_t, std::pair<llama_token, int>> next2;

    static inline uint64_t h4(llama_token a, llama_token b, llama_token c, llama_token d) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a));
        x = x * 1000003ULL ^ static_cast<uint32_t>(b);
        x = x * 1000003ULL ^ static_cast<uint32_t>(c);
        x = x * 1000003ULL ^ static_cast<uint32_t>(d);
        return x;
    }
    static inline uint64_t h3(llama_token a, llama_token b, llama_token c) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a));
        x = x * 1000003ULL ^ static_cast<uint32_t>(b);
        x = x * 1000003ULL ^ static_cast<uint32_t>(c);
        return x;
    }
    static inline uint64_t h2(llama_token a, llama_token b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }

    void build_from_tokens(const std::vector<llama_token> & toks, int /*max_m*/ = 16) {
        std::unordered_map<uint64_t, int> freq4, freq3, freq2;
        freq4.reserve(toks.size());
        freq3.reserve(toks.size() / 2);
        freq2.reserve(toks.size() / 4);
        for (size_t i = 4; i < toks.size(); ++i) {
            llama_token t = toks[i];
            uint64_t k4 = h4(toks[i - 4], toks[i - 3], toks[i - 2], toks[i - 1]);
            int c4 = ++freq4[k4 * 1000003ULL ^ static_cast<uint32_t>(t)];
            auto & b4 = next4[k4];
            if (c4 > b4.second) { b4 = {t, c4}; }

            uint64_t k3 = h3(toks[i - 3], toks[i - 2], toks[i - 1]);
            int c3 = ++freq3[k3 * 1000003ULL ^ static_cast<uint32_t>(t)];
            auto & b3 = next3[k3];
            if (c3 > b3.second) { b3 = {t, c3}; }

            uint64_t k2 = h2(toks[i - 2], toks[i - 1]);
            int c2 = ++freq2[k2 * 1000003ULL ^ static_cast<uint32_t>(t)];
            auto & b2 = next2[k2];
            if (c2 > b2.second) { b2 = {t, c2}; }
        }
    }

    // Propose ONE next draft token (or full live ngram-simple span) given virtual sequence (base_toks + extra_toks).
    // First tries live ngram-simple over the FULL prompt+output (captures ISA examples, helpers, & failed body!).
    // Otherwise returns the chained static/online Markov 4->3->2-gram prediction.
    bool propose_next(
        const std::vector<llama_token> & base_toks,
        const std::vector<llama_token> & extra_toks,
        std::vector<llama_token> & out_span,
        int max_take
    ) const {
        out_span.clear();
        size_t nb = base_toks.size();
        size_t ne = extra_toks.size();
        size_t n = nb + ne;
        if (n < 4 || max_take <= 0) return false;
        auto at = [&](size_t idx) -> llama_token {
            return (idx < nb) ? base_toks[idx] : extra_toks[idx - nb];
        };

        // 1. Live ngram-simple scan (4-gram, then 3-gram) over ENTIRE prompt + output!
        //    Fast (<3 us for n<=2048) and hits both ISA prompt examples AND Upgrade-1 failed_body lines!
        for (int ng : {4, 3}) {
            if (n <= static_cast<size_t>(ng + 1)) continue;
            llama_token tail[4];
            for (int k = 0; k < ng; ++k) tail[k] = at(n - ng + k);
            for (int i = static_cast<int>(n) - ng - 1; i >= 0; --i) {
                if (at(static_cast<size_t>(i)) != tail[0]) continue;
                bool match = true;
                for (int k = 1; k < ng; ++k) {
                    if (at(static_cast<size_t>(i + k)) != tail[k]) { match = false; break; }
                }
                if (match) {
                    size_t avail = n - (static_cast<size_t>(i) + ng);
                    size_t take = std::min<size_t>(static_cast<size_t>(max_take), avail);
                    out_span.reserve(take);
                    for (size_t j = 0; j < take; ++j) out_span.push_back(at(static_cast<size_t>(i) + ng + j));
                    return !out_span.empty();
                }
            }
        }

        // 2. Chained static/online Rig Markov cache (4-gram -> 3-gram -> 2-gram)
        auto it4 = next4.find(h4(at(n - 4), at(n - 3), at(n - 2), at(n - 1)));
        if (it4 != next4.end()) {
            out_span.push_back(it4->second.first);
            return true;
        }
        auto it3 = next3.find(h3(at(n - 3), at(n - 2), at(n - 1)));
        if (it3 != next3.end()) {
            out_span.push_back(it3->second.first);
            return true;
        }
        auto it2 = next2.find(h2(at(n - 2), at(n - 1)));
        if (it2 != next2.end()) {
            out_span.push_back(it2->second.first);
            return true;
        }
        return false;
    }

    // Dynamic online update from generated Rig tokens (only fills unseen or low-count n-grams!)
    void update_dynamic(const std::vector<llama_token> & toks) {
        if (toks.size() < 6) return;
        for (size_t i = 4; i < toks.size(); ++i) {
            llama_token t = toks[i];
            uint64_t k4 = h4(toks[i - 4], toks[i - 3], toks[i - 2], toks[i - 1]);
            auto it4 = next4.find(k4);
            if (it4 == next4.end() || it4->second.second <= 2) {
                next4[k4] = {t, 2};
            }
            uint64_t k3 = h3(toks[i - 3], toks[i - 2], toks[i - 1]);
            if (next3.find(k3) == next3.end()) {
                next3[k3] = {t, 1};
            }
        }
    }
};

// ===========================================================================
// Llama Engine Wrapper (KV Prefix Cache + Speculative Verify + Lazy SSA Mask)
// ===========================================================================

struct ServerConfig {
    std::string model_path;
    std::string ngram_corpus;
    int port = 18090;
    int n_ctx = 4096;
    int draft_max = 16;
    bool enable_mask = true;
    bool enable_factorspec = true;
    bool enable_spec = true;
    bool no_think = false;
};

struct GenResult {
    std::string text;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    double mask_cpu_us_total = 0.0;
    int mask_interventions = 0;
    int factorspec_forced = 0;
    int draft_proposed = 0;
    int draft_accepted = 0;
};

struct LlamaEngine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    std::vector<std::string> pieces;
    std::vector<llama_token> prev_kv_tokens;
    StaticNgramCache ngram;
    ServerConfig cfg;

    bool init(const ServerConfig & c) {
        cfg = c;
        llama_backend_init();

        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = 99;
        model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
        if (!model) {
            std::fprintf(stderr, "Failed to load model: %s\n", cfg.model_path.c_str());
            return false;
        }
        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);

        auto cparams = llama_context_default_params();
        cparams.n_ctx = cfg.n_ctx;
        cparams.n_batch = 512;
        cparams.n_ubatch = 256;
        cparams.n_seq_max = 1;
        cparams.n_threads = 8;
        cparams.n_threads_batch = 8;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.offload_kqv = true;
        cparams.no_perf = true;
        ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            std::fprintf(stderr, "Failed to init llama_context\n");
            return false;
        }

        // Pre-cache all decoded token pieces for O(1) zero-alloc CPU SSA checks!
        pieces.resize(n_vocab);
        char buf[256];
        for (int i = 0; i < n_vocab; ++i) {
            int n = llama_token_to_piece(vocab, i, buf, sizeof(buf), 0, false);
            if (n > 0) pieces[i].assign(buf, static_cast<size_t>(n));
        }

        // Build zero-VRAM static Rig n-gram cache from training-only corpus
        if (!cfg.ngram_corpus.empty()) {
            std::ifstream ifs(cfg.ngram_corpus);
            if (ifs) {
                std::stringstream ss;
                ss << ifs.rdbuf();
                std::string txt = ss.str();
                auto toks = tokenize(txt, false);
                ngram.build_from_tokens(toks, cfg.draft_max);
                std::fprintf(
                    stderr,
                    "[FactorSpec] Built chained static Rig n-gram cache from %zu tokens (4-grams=%zu, 3-grams=%zu, 2-grams=%zu)\n",
                    toks.size(), ngram.next4.size(), ngram.next3.size(), ngram.next2.size()
                );
            }
        }
        return true;
    }

    ~LlamaEngine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
    }

    std::vector<llama_token> tokenize(const std::string & text, bool parse_special) const {
        int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, false, parse_special);
        if (n == INT32_MIN) return {};
        int32_t need = (n < 0) ? -n : n;
        std::vector<llama_token> out(need);
        int32_t got = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), out.data(), need, false, parse_special);
        if (got < 0) return {};
        out.resize(static_cast<size_t>(got));
        return out;
    }

    std::string format_chat(const std::vector<std::pair<std::string, std::string>> & msgs) const {
        // ChatML template used by Qwen2.5-Coder and Qwen3
        std::string out;
        for (const auto & [role, content] : msgs) {
            out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        if (cfg.no_think) {
            out += "<think>\n\n</think>\n\n";
        }
        return out;
    }

    // Lazy top-1 / top-64 / full-vocab greedy SSA-masked argmax (<1-5 us/step average!)
    llama_token sample_greedy_masked(
        const float * logits,
        const RigSsaState & ssa,
        bool use_mask,
        int & interventions,
        double & mask_us_acc
    ) const {
        // Fast argmax pass
        llama_token best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        if (!use_mask || ssa.mode != OutMode::RIG_BODY_ACTIVE || interventions >= 6) {
            return best_id;  // Circuit breaker prevents 512-token runaway loops!
        }
        auto t0 = Clock::now();
        if (llama_vocab_is_eog(vocab, best_id)) {
            // NEVER trap EOG — let model terminate cleanly so rigc repairs in 0.2ms!
            mask_us_acc += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            return best_id;
        }
        if (ssa.is_piece_allowed(pieces[best_id])) {
            mask_us_acc += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            return best_id;
        }

        // Top-1 violated a Rig SSA invariant! Scan top-64 candidates cleanly.
        ++interventions;
        struct Cand { float v; llama_token id; };
        std::vector<Cand> top;
        top.reserve(n_vocab);
        for (int i = 0; i < n_vocab; ++i) top.push_back({logits[i], i});
        int k = std::min(64, n_vocab);
        std::partial_sort(top.begin(), top.begin() + k, top.end(), [](const Cand & a, const Cand & b) {
            return a.v > b.v;
        });
        for (int j = 0; j < k; ++j) {
            llama_token cid = top[j].id;
            if (llama_vocab_is_eog(vocab, cid)) {
                mask_us_acc += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                return cid;
            }
            if (ssa.is_piece_allowed(pieces[cid])) {
                mask_us_acc += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                return cid;
            }
        }
        // Fallback: never trap; return unconstrained argmax if top-64 all blocked
        mask_us_acc += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        return best_id;
    }

    bool eval_tokens(const std::vector<llama_token> & toks, int start_pos, bool logits_all_last_batch) {
        int total = static_cast<int>(toks.size());
        int offset = 0;
        const int chunk_max = 512;
        while (offset < total) {
            int n = std::min(chunk_max, total - offset);
            llama_batch batch = llama_batch_init(n, 0, 1);
            batch.n_tokens = n;
            bool is_final = (offset + n == total);
            for (int i = 0; i < n; ++i) {
                batch.token[i] = toks[offset + i];
                batch.pos[i] = start_pos + offset + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (is_final && (logits_all_last_batch || i == n - 1)) ? 1 : 0;
            }
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) return false;
            offset += n;
        }
        return true;
    }

    GenResult generate(const ChatReq & req) {
        GenResult res;
        std::string prompt_str = format_chat(req.messages);
        auto prompt_toks = tokenize(prompt_str, true);
        res.prompt_tokens = static_cast<int>(prompt_toks.size());

        // Extract RigSpec from user message for stateful SSA masker
        std::string user_msg;
        for (const auto & [r, c] : req.messages) {
            if (r == "user") user_msg = c;
        }
        RigSsaState ssa;
        ssa.reset(parse_rig_spec_from_user_prompt(user_msg));

        // Exact KV prefix cache reuse!
        auto t_p0 = Clock::now();
        size_t lcp = 0;
        size_t lim = std::min(prev_kv_tokens.size(), prompt_toks.size());
        while (lcp < lim && prev_kv_tokens[lcp] == prompt_toks[lcp]) ++lcp;
        // Keep at least 1 token to evaluate so logits at last prompt position are ready
        if (lcp == prompt_toks.size() && lcp > 0) --lcp;

        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(lcp), -1);
        res.cached_tokens = static_cast<int>(lcp);

        std::vector<llama_token> suffix(prompt_toks.begin() + lcp, prompt_toks.end());
        if (!eval_tokens(suffix, static_cast<int>(lcp), false)) {
            prev_kv_tokens.clear();
            llama_memory_clear(mem, true);
            return res;
        }
        res.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_p0).count();

        std::vector<llama_token> all_toks = prompt_toks;
        int cur_pos = static_cast<int>(prompt_toks.size());

        auto t_d0 = Clock::now();
        // Sample token 0 from prompt's final logits (-1 = always last token of last decoded chunk!)
        float * logits0 = llama_get_logits_ith(ctx, -1);
        if (!logits0) return res;
        llama_token cur_tok = sample_greedy_masked(logits0, ssa, cfg.enable_mask, res.mask_interventions, res.mask_cpu_us_total);

        while (res.completion_tokens < req.max_tokens && !llama_vocab_is_eog(vocab, cur_tok)) {
            // Commit cur_tok
            all_toks.push_back(cur_tok);
            res.text += pieces[cur_tok];
            ssa.feed_piece(pieces[cur_tok]);
            ++res.completion_tokens;
            if (res.completion_tokens >= req.max_tokens) break;
            if (cur_pos + cfg.draft_max + 2 >= cfg.n_ctx) break;

            // Build speculative draft buffer (interleaved FactorSpec forced tokens + chained ngram-simple/cache!)
            std::vector<llama_token> draft;
            if (cfg.enable_spec) {
                int budget = std::min(cfg.draft_max, req.max_tokens - res.completion_tokens);
                const bool need_sim = (cfg.enable_mask || cfg.enable_factorspec);
                RigSsaState sim;
                if (need_sim) sim = ssa;
                std::vector<llama_token> span;

                while (static_cast<int>(draft.size()) < budget) {
                    int rem = budget - static_cast<int>(draft.size());
                    bool progressed = false;

                    // 1. FactorSpec deterministic forced-token injection (fires at start AND mid-draft!)
                    if (cfg.enable_factorspec) {
                        auto tf0 = Clock::now();
                        std::string forced = sim.forced_continuation();
                        if (!forced.empty()) {
                            auto ftoks = tokenize(forced, false);
                            for (llama_token ft : ftoks) {
                                if (static_cast<int>(draft.size()) >= budget) break;
                                if (cfg.enable_mask && sim.mode == OutMode::RIG_BODY_ACTIVE && !sim.is_piece_allowed(pieces[ft])) break;
                                draft.push_back(ft);
                                sim.feed_piece(pieces[ft]);
                                ++res.factorspec_forced;
                                progressed = true;
                            }
                        }
                        res.mask_cpu_us_total += std::chrono::duration<double, std::micro>(Clock::now() - tf0).count();
                        if (progressed) continue;
                    }

                    // 2. Live prompt/output ngram-simple span OR chained Markov 4->3->2-gram step
                    if (!ngram.propose_next(all_toks, draft, span, rem) || span.empty()) break;
                    bool ok = false;
                    for (llama_token nt : span) {
                        if (static_cast<int>(draft.size()) >= budget) break;
                        if (llama_vocab_is_eog(vocab, nt)) { ok = false; break; }
                        if (cfg.enable_mask && sim.mode == OutMode::RIG_BODY_ACTIVE && !sim.is_piece_allowed(pieces[nt])) {
                            ok = false;
                            break;  // Never send an SSA-invalid draft token to GPU!
                        }
                        draft.push_back(nt);
                        if (need_sim) sim.feed_piece(pieces[nt]);
                        ok = true;
                        // Yield back to FactorSpec if a deterministic forced continuation just became available!
                        if (cfg.enable_factorspec && !sim.forced_continuation().empty()) break;
                    }
                    if (!ok) break;
                }
            }

            // Batched GPU verification pass: [cur_tok, draft[0], ..., draft[k-1]] in ONE GEMM!
            std::vector<llama_token> verify_batch;
            verify_batch.reserve(1 + draft.size());
            verify_batch.push_back(cur_tok);
            verify_batch.insert(verify_batch.end(), draft.begin(), draft.end());

            if (!eval_tokens(verify_batch, cur_pos, true)) break;
            res.draft_proposed += static_cast<int>(draft.size());

            // Verify each draft token against GPU logits + lazy SSA mask!
            int accepted = 0;
            llama_token next_tok = 0;
            for (int i = 0; i <= static_cast<int>(draft.size()); ++i) {
                float * li = llama_get_logits_ith(ctx, i);
                llama_token target = sample_greedy_masked(li, ssa, cfg.enable_mask, res.mask_interventions, res.mask_cpu_us_total);
                if (i < static_cast<int>(draft.size()) && target == draft[i]) {
                    // Draft token accepted!
                    ++accepted;
                    ++res.draft_accepted;
                    all_toks.push_back(target);
                    res.text += pieces[target];
                    ssa.feed_piece(pieces[target]);
                    ++res.completion_tokens;
                    if (res.completion_tokens >= req.max_tokens || llama_vocab_is_eog(vocab, target)) {
                        next_tok = llama_vocab_eos(vocab);
                        break;
                    }
                } else {
                    next_tok = target;
                    break;
                }
            }

            // Advance cur_pos by (1 + accepted) and prune rejected draft KV entries!
            int kept = 1 + accepted;
            int total_eval = static_cast<int>(verify_batch.size());
            if (kept < total_eval) {
                llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(cur_pos + kept), -1);
            }
            cur_pos += kept;
            cur_tok = next_tok;
        }

        res.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_d0).count();
        if (all_toks.size() > prompt_toks.size() + 8) {
            std::vector<llama_token> gen_only(all_toks.begin() + prompt_toks.size(), all_toks.end());
            ngram.update_dynamic(gen_only);
        }
        prev_kv_tokens = all_toks;
        return res;
    }
};

// ===========================================================================
// Minimal HTTP/1.1 Server (`/health` + `/v1/chat/completions`)
// ===========================================================================

void send_http(int fd, int status, const std::string & body) {
    std::string status_txt = (status == 200) ? "200 OK" : "400 Bad Request";
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_txt << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    size_t sent = 0;
    while (sent < resp.size()) {
        ssize_t n = ::send(fd, resp.data() + sent, resp.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

bool read_http_request(int fd, std::string & method, std::string & path, std::string & body) {
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                // Case-insensitive Content-Length search
                std::string low = hdrs;
                std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return std::tolower(c); });
                auto clp = low.find("content-length:");
                if (clp != std::string::npos) {
                    size_t v = clp + 15;
                    while (v < low.size() && low[v] == ' ') ++v;
                    content_len = std::stoull(low.substr(v));
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
            break;
        }
    }
    if (header_end == std::string::npos) return false;
    auto first_nl = raw.find("\r\n");
    std::istringstream iss(raw.substr(0, first_nl));
    iss >> method >> path;
    body = raw.substr(header_end + 4, content_len);
    return true;
}

int run_self_test() {
    auto fail = [](const char * msg) {
        std::fprintf(stderr, "SELF-TEST FAILED: %s\n", msg);
        return 1;
    };

    // 1. Parse RigSpec from v3_compact prompt
    std::string prompt =
        "Task: Replace ONLY the body of `sum_arr`.\n"
        "Required signature: params=['ptr', 'i64'], ret=i64, effects=['pure', 'no_alloc', 'leaf']\n"
        "Target function header (immutable):\n"
        "fn sum_arr(%a: ptr, %n: i64) -> i64\n  effects [pure, no_alloc, leaf]\n{\n";
    RigSpec sp = parse_rig_spec_from_user_prompt(prompt);
    if (sp.expected_ret != "i64" || !sp.is_pure || !sp.no_alloc || !sp.is_leaf) return fail("spec parse flags");
    if (sp.init_params["%a"] != "ptr" || sp.init_params["%n"] != "i64") return fail("spec parse params");

    // 2. Token-0 CLARIFY stays completely passive (zero TokDrift!)
    RigSsaState st;
    st.reset(sp);
    if (!st.is_piece_allowed("CLARIFY")) return fail("clarify blocked at token 0");
    st.feed_piece("CLARIFY: What should happen when %n == 0?");
    if (st.mode != OutMode::CLARIFY_PASSIVE) return fail("clarify mode not passive");
    if (!st.is_piece_allowed("; anything # allowed in clarify")) return fail("clarify passive blocked text");

    // 3. Rig body active + FactorSpec forced continuations
    st.reset(sp);
    st.feed_piece("```");
    if (st.forced_continuation() != "rig\nentry:\n") return fail("factorspec fence header");
    st.feed_piece("rig\nentry:\n");
    if (st.mode != OutMode::RIG_BODY_ACTIVE) return fail("body active");

    // 4. Valid SSA + FactorSpec ' = ' forced continuation
    st.feed_piece("  %e: bool");
    if (st.forced_continuation() != " = ") return fail("factorspec assign eq");
    st.feed_piece(" = le.i64 %n, 0:i64\n");

    // 5. Redefined value blocked
    st.feed_piece("  %e");
    if (st.is_piece_allowed(": i64")) return fail("redefined_value not blocked");
    st.cur_line.clear();

    // 6. Undef value & type mismatch blocked
    st.feed_piece("  %x: i64 = add.i64 %n, ");
    if (st.is_piece_allowed("%nope\n")) return fail("undef_value not blocked");
    if (st.is_piece_allowed("%e\n")) return fail("type_mismatch bool->i64 not blocked");
    if (st.is_piece_allowed("%a\n")) return fail("type_mismatch ptr->i64 not blocked");
    if (!st.is_piece_allowed("%n\n")) return fail("valid i64 operand blocked");
    st.cur_line.clear();

    // 7. Effects enforcement (pure bans store, no_alloc bans alloca, leaf bans call)
    st.feed_piece("  ");
    if (st.is_piece_allowed("store.i64 %a, %n\n")) return fail("pure store not blocked");
    if (st.is_piece_allowed("call helper(%n)\n")) return fail("leaf call not blocked");
    if (st.is_piece_allowed("%tmp: ptr = alloca 8:i64\n")) return fail("no_alloc alloca not blocked");
    if (st.is_piece_allowed("; comment\n")) return fail("comment not blocked");
    if (st.is_piece_allowed("%m: i64 = min.i64 %n, 0:i64\n")) return fail("min.i64 not blocked");
    st.cur_line.clear();

    // 8. Missing terminator blocked before closing fence or new block
    if (st.is_piece_allowed("```")) return fail("unterminated close fence not blocked");
    if (st.is_piece_allowed("loop(%i: i64):")) return fail("unterminated new block not blocked");

    // 9. Valid br + block params + ret type check
    st.feed_piece("  br %e, done(0:i64), loop(0:i64, 0:i64)\n");
    if (!st.block_terminated) return fail("br did not mark terminated");
    if (!st.is_piece_allowed("loop(%i: i64, %acc: i64):\n")) return fail("valid block header blocked");
    st.feed_piece("loop(%i: i64, %acc: i64):\n");
    if (st.defined_vals["%i"] != "i64" || st.defined_vals["%acc"] != "i64") return fail("block params not registered");
    st.feed_piece("  %off: i64 = mul.i64 %i, 8:i64\n");
    st.feed_piece("  %p: ptr = ptradd.ptr %a, %off\n");
    st.feed_piece("  %v: i64 = load.i64 %p\n");
    st.feed_piece("  br done(%v)\n");
    st.feed_piece("done(%r: i64):\n");
    st.feed_piece("  ret");
    if (st.is_piece_allowed("\n")) return fail("bare ret allowed in i64 fn");
    if (st.is_piece_allowed(" %e\n")) return fail("bool ret allowed in i64 fn");
    if (!st.is_piece_allowed(" %r\n")) return fail("valid i64 ret blocked");
    st.feed_piece(" %r\n");
    if (!st.is_piece_allowed("```")) return fail("valid closing fence blocked");

    // 10. Void function forces bare ret\n
    RigSpec vsp = sp;
    vsp.expected_ret = "void";
    st.reset(vsp);
    st.feed_piece("```rig\nentry:\n  ret");
    if (st.forced_continuation() != "\n") return fail("void ret factorspec");
    if (st.is_piece_allowed(" 0:i64\n")) return fail("void ret allowed value");
    if (!st.is_piece_allowed("\n")) return fail("void bare ret blocked");

    std::printf("FactorSpec RigSsaState self-test: ALL 10 CHECKS PASSED\n");
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    ServerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--self-test") return run_self_test();
        if ((a == "-m" || a == "--model") && i + 1 < argc) cfg.model_path = argv[++i];
        else if (a == "--ngram-corpus" && i + 1 < argc) cfg.ngram_corpus = argv[++i];
        else if (a == "--port" && i + 1 < argc) cfg.port = std::stoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) cfg.n_ctx = std::stoi(argv[++i]);
        else if (a == "--draft-max" && i + 1 < argc) cfg.draft_max = std::stoi(argv[++i]);
        else if (a == "--mask" && i + 1 < argc) cfg.enable_mask = (std::string(argv[++i]) == "on");
        else if (a == "--factorspec" && i + 1 < argc) cfg.enable_factorspec = (std::string(argv[++i]) == "on");
        else if (a == "--spec" && i + 1 < argc) cfg.enable_spec = (std::string(argv[++i]) == "on");
        else if (a == "--no-think") cfg.no_think = true;
    }
    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <model.gguf> [--ngram-corpus <txt>] [--port 18090] [--mask on|off] [--factorspec on|off] [--spec on|off] [--no-think]\n", argv[0]);
        return 1;
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    LlamaEngine engine;
    if (!engine.init(cfg)) return 1;

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        return 1;
    }
    ::listen(sfd, 16);
    std::fprintf(
        stderr,
        "[FactorSpec] Ready on 127.0.0.1:%d | mask=%d factorspec=%d spec=%d draft_max=%d no_think=%d\n",
        cfg.port, cfg.enable_mask ? 1 : 0, cfg.enable_factorspec ? 1 : 0,
        cfg.enable_spec ? 1 : 0, cfg.draft_max, cfg.no_think ? 1 : 0
    );
    std::fflush(stderr);

    while (!g_stop) {
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        std::string method, path, body;
        if (read_http_request(cfd, method, path, body)) {
            if (path == "/health") {
                send_http(cfd, 200, "{\"status\":\"ok\"}");
            } else if (path == "/v1/chat/completions") {
                ChatReq req;
                if (!parse_chat_req(body, req)) {
                    send_http(cfd, 400, "{\"error\":\"invalid json\"}");
                } else {
                    auto g = engine.generate(req);
                    double tok_s = (g.decode_ms > 0.0) ? (g.completion_tokens / (g.decode_ms / 1000.0)) : 0.0;
                    double p_tok_s = (g.prompt_ms > 0.0) ? ((g.prompt_tokens - g.cached_tokens) / (g.prompt_ms / 1000.0)) : 0.0;
                    double us_per_step = (g.completion_tokens > 0) ? (g.mask_cpu_us_total / g.completion_tokens) : 0.0;
                    std::ostringstream out;
                    out << "{\"id\":\"fs-1\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,"
                        << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(g.text) << "\"},"
                        << "\"finish_reason\":\"stop\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << g.prompt_tokens
                        << ",\"completion_tokens\":" << g.completion_tokens
                        << ",\"total_tokens\":" << (g.prompt_tokens + g.completion_tokens) << "},"
                        << "\"timings\":{\"prompt_n\":" << g.prompt_tokens
                        << ",\"cache_n\":" << g.cached_tokens
                        << ",\"predicted_n\":" << g.completion_tokens
                        << ",\"prompt_ms\":" << g.prompt_ms
                        << ",\"predicted_ms\":" << g.decode_ms
                        << ",\"prompt_per_second\":" << p_tok_s
                        << ",\"predicted_per_second\":" << tok_s
                        << ",\"mask_cpu_us_per_step\":" << us_per_step
                        << ",\"mask_interventions\":" << g.mask_interventions
                        << ",\"factorspec_forced\":" << g.factorspec_forced
                        << ",\"draft_proposed\":" << g.draft_proposed
                        << ",\"draft_accepted\":" << g.draft_accepted << "}}";
                    send_http(cfd, 200, out.str());
                }
            } else {
                send_http(cfd, 400, "{\"error\":\"not found\"}");
            }
        }
        ::close(cfd);
    }
    ::close(sfd);
    return 0;
}
