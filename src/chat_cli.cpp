#include "pocketforge/version.hpp"
#include "pocketforge/chat_cli.hpp"

#include "pocketforge/generation.hpp"
#include "pocketforge/qwen35_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace pocketforge {
namespace {

struct ChatMessage {
    std::string role; // "user" or "assistant"
    std::string content;
    std::string timestamp;
};

struct ChatSession {
    std::size_t id = 1;
    std::string title = "New Chat";
    std::string system_prompt;
    std::string summary;
    std::string created_at;
    std::string updated_at;
    std::vector<ChatMessage> messages;
};

struct TerminalStyle {
#ifdef _WIN32
    DWORD original_mode = 0;
    UINT original_input_cp = GetConsoleCP(), original_output_cp = GetConsoleOutputCP();
    ~TerminalStyle() {
        if (tty_out) {
            SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), original_mode);
            SetConsoleOutputCP(original_output_cp);
        }
        if (tty_in) SetConsoleCP(original_input_cp);
    }
#endif
    bool ansi = false;
    bool tty_out = false;
    bool tty_in = false;
    bool interactive_tui = false;

    void init() noexcept {
#ifdef _WIN32
        HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
        HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD in_mode = 0, out_mode = 0;
        tty_in = (hIn != INVALID_HANDLE_VALUE && hIn != nullptr && GetConsoleMode(hIn, &in_mode) != 0);
        tty_out = (hOut != INVALID_HANDLE_VALUE && hOut != nullptr && GetConsoleMode(hOut, &out_mode) != 0);
        original_mode = out_mode;
        if (tty_out) SetConsoleOutputCP(CP_UTF8);
        if (tty_in) SetConsoleCP(CP_UTF8);
        if (tty_out) {
            ansi = SetConsoleMode(hOut, out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
        }
        interactive_tui = tty_in && tty_out && ansi;
#else
        tty_in = isatty(fileno(stdin)) != 0;
        tty_out = isatty(fileno(stdout)) != 0;
        ansi = tty_out;
        interactive_tui = false; // Win32 console event loop below; POSIX uses clean line fallback.
#endif
        if (const char* env = std::getenv("NO_COLOR"); env && *env) ansi = false;
    }

    const char* reset() const noexcept { return ansi ? "\x1b[0m" : ""; }
    const char* bold() const noexcept { return ansi ? "\x1b[1m" : ""; }
    const char* dim() const noexcept { return ansi ? "\x1b[38;2;150;164;181m" : ""; }
    const char* muted() const noexcept { return ansi ? "\x1b[38;2;91;109;128m" : ""; }
    const char* accent() const noexcept { return ansi ? "\x1b[38;2;255;173;100m" : ""; }
    const char* accent_bold() const noexcept { return ansi ? "\x1b[1;38;2;255;173;100m" : ""; }
    const char* flame() const noexcept { return ansi ? "\x1b[38;2;255;98;64m" : ""; }
    const char* glow() const noexcept { return ansi ? "\x1b[38;2;255;223;143m" : ""; }
    const char* cyan() const noexcept { return ansi ? "\x1b[38;2;105;211;209m" : ""; }
    const char* green() const noexcept { return ansi ? "\x1b[38;2;127;218;174m" : ""; }
    const char* yellow() const noexcept { return ansi ? "\x1b[38;2;245;158;11m" : ""; }
    const char* red() const noexcept { return ansi ? "\x1b[38;2;248;113;113m" : ""; }
    const char* bright() const noexcept { return reset(); }
};

std::string now_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[32]{};
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d",
                  tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                  tm_buf.tm_hour, tm_buf.tm_min);
    return buf;
}

std::string trim_copy(std::string_view sv) {
    if (sv.size() >= 3 && static_cast<unsigned char>(sv[0]) == 0xef &&
        static_cast<unsigned char>(sv[1]) == 0xbb && static_cast<unsigned char>(sv[2]) == 0xbf) {
        sv.remove_prefix(3);
    }
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
        sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
        sv.remove_suffix(1);
    return std::string(sv);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& ch : out)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

bool starts_with_icase(std::string_view text, std::string_view prefix) {
    if (prefix.size() > text.size()) return false;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool contains_icase(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) return true;
    const std::string h = to_lower_ascii(haystack);
    const std::string n = to_lower_ascii(needle);
    return h.find(n) != std::string::npos;
}


std::size_t utf8_prev_boundary(std::string_view sv, std::size_t pos) noexcept {
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 && (static_cast<unsigned char>(sv[pos]) & 0xc0u) == 0x80u) --pos;
    return pos;
}

std::size_t utf8_next_boundary(std::string_view sv, std::size_t pos) noexcept {
    if (pos >= sv.size()) return sv.size();
    ++pos;
    while (pos < sv.size() && (static_cast<unsigned char>(sv[pos]) & 0xc0u) == 0x80u) ++pos;
    return pos;
}
// Windows terminals generally use two cells for CJK and emoji, zero for combining marks.
std::size_t cell_width(std::string_view ch) {
    if (ch.empty()) return 0;
    unsigned cp = static_cast<unsigned char>(ch.front());
    if (cp < 128) return 1;
    cp &= ch.size() == 2 ? 31 : ch.size() == 3 ? 15 : 7;
    for (std::size_t i = 1; i < ch.size(); ++i) cp = (cp << 6) | (ch[i] & 63);
    if ((cp >= 0x300 && cp <= 0x36f) || cp == 0x200d || (cp >= 0xfe00 && cp <= 0xfe0f)) return 0;
    return (cp >= 0x1100 && cp <= 0x115f) || (cp >= 0x2e80 && cp <= 0xa4cf) ||
           (cp >= 0xac00 && cp <= 0xd7a3) || (cp >= 0xf900 && cp <= 0xfaff) ||
           (cp >= 0xff01 && cp <= 0xff60) || (cp >= 0x1f300 && cp <= 0x1faff) ||
           (cp >= 0x20000 && cp <= 0x3fffd) ? 2 : 1;
}

std::size_t display_cols(std::string_view s) {
    std::size_t cols = 0;
    while (!s.empty()) {
        auto n = utf8_next_boundary(s, 0);
        cols += cell_width(s.substr(0, n));
        s.remove_prefix(n);
    }
    return cols;
}

std::string utf8_truncate_cols(std::string_view s, std::size_t limit) {
    std::size_t i = 0;
    while (i < s.size()) {
        const auto next = utf8_next_boundary(s, i);
        auto w = cell_width(s.substr(i, next - i));
        if (w > limit) break;
        limit -= w;
        i = next;
    }
    return std::string(s.substr(0, i));
}

std::string terminal_text(std::string_view s, bool multiline = false) {
    std::string clean(s);
    for (char& c : clean) {
        if (multiline && (c == '\n' || c == '\t')) continue;
        if (static_cast<unsigned char>(c) < 32 || c == 127) c = ' ';
    }
    return clean;
}

constexpr std::string_view prompt_prefix = "  › ";

// The label text, editable prompt and transcript share one left edge.
std::size_t message_margin(std::size_t columns) {
    return columns >= 12 ? display_cols(prompt_prefix) : 0;
}

// Wrap on visible cells, keeping terminal styles attached to the word.
class MessageLayout {
    std::size_t used_ = 0;
    std::size_t spaces_ = 0;
    std::string word_;
    std::size_t word_width_ = 0;
    bool direct_ = true;

public:
    std::string wrap(std::string_view text, std::size_t columns,
                       std::size_t hanging = 0) {
        const auto margin = message_margin(columns);
        const auto width = margin ? columns - 2 * margin : std::max<std::size_t>(2, columns) - 1;
        std::string output;
        auto newline = [&] {
            output += '\n';
            used_ = spaces_ = 0;
            direct_ = true;
        };
        auto flush_word = [&] {
            if (word_.empty()) return;
            if (used_ && used_ + spaces_ + word_width_ > width) {
                newline();
                if (hanging + word_width_ <= width) spaces_ = hanging;
            }
            if (!used_) {
                output.append(margin, ' ');
                // Retain indentation on explicit newlines, including code blocks.
                if (spaces_ + word_width_ > width) spaces_ = 0;
            }
            output.append(spaces_, ' ');
            output += word_;
            used_ += spaces_ + word_width_;
            word_.clear();
            spaces_ = word_width_ = 0;
        };
        while (!text.empty()) {
            if (text.starts_with("\x1b[")) {
                const auto end = text.find('m');
                if (end != text.npos) {
                    word_ += text.substr(0, end + 1);
                    text.remove_prefix(end + 1);
                    continue;
                }
            }
            auto ch = text.substr(0, utf8_next_boundary(text, 0));
            text.remove_prefix(ch.size());
            if (ch == "\n" || ch == " " || ch == "\t") {
                flush_word();
                if (ch == "\n") newline();
                else {
                    spaces_ += ch == "\t" ? 4 : 1;
                    direct_ = !used_;
                }
                continue;
            }
            word_ += ch;
            word_width_ += cell_width(ch);
            if (direct_ || used_ + spaces_ + word_width_ > width) flush_word();
        }
        flush_word();
        return output;
    }
};

std::string format_message(std::string_view text, std::size_t columns) {
    return MessageLayout{}.wrap(terminal_text(text, true), columns);
}

// Markdown is a display transform. Only the renderer inserts SGR sequences,
// after terminal_text has filtered control characters from the model.
std::size_t styled_cols(std::string_view text) {
    std::size_t width = 0;
    while (!text.empty()) {
        const auto esc = text.find('\x1b');
        width += display_cols(text.substr(0, esc));
        if (esc == text.npos) break;
        const auto end = text.find('m', esc);
        if (end == text.npos) break;
        text.remove_prefix(end + 1);
    }
    return width;
}

class ReplyMarkdown {
    const TerminalStyle& st;
    std::string fence, language;
    std::size_t indent = 0;
    bool block_comment = false;
    bool preview = false;

    static bool ident(unsigned char c) { return std::isalnum(c) || c == '_'; }

    std::string highlight(std::string_view s) {
        constexpr std::string_view keywords =
            " auto bool break case char class const constexpr continue def do double else enum "
            " export extern false float fn for from func function if import in int interface "
            " let long namespace new null nullptr private public return short signed sizeof "
            " static string struct switch template this throw true try typedef unsigned using "
            " var void while yield async await as catch except None True False self mut pub ";
        const bool hash_comments = language == "py" || language == "python" || language == "sh" ||
            language == "bash" || language == "shell" || language == "powershell" ||
            language == "ps1" || language == "yaml" || language == "ruby";
        std::string out;
        for (std::size_t i = 0; i < s.size();) {
            const auto start = i;
            const char* color = "";
            const auto rest = s.substr(i);
            if (block_comment || (!hash_comments && rest.starts_with("/*"))) {
                const auto end = s.find("*/", i + (block_comment ? 0 : 2));
                block_comment = end == s.npos;
                i = block_comment ? s.size() : end + 2;
                color = st.dim();
            } else if (rest.starts_with("//") || (hash_comments && s[i] == '#') ||
                       (language == "sql" && rest.starts_with("--"))) {
                color = st.dim();
                i = s.size();
            } else if (s[i] == '#' && s.find_first_not_of(" \t") == i) {
                color = st.red();
                i = s.size();
            } else if (s[i] == '"' || s[i] == '\'' || s[i] == '`') {
                const char quote = s[i++];
                while (i < s.size()) {
                    const char c = s[i++];
                    if (c == quote) break;
                    if (c == '\\' && i < s.size()) ++i;
                }
                color = st.glow();
            } else if (ident(s[i])) {
                while (i < s.size() && ident(s[i])) ++i;
                const auto word = s.substr(start, i - start);
                if (std::isdigit(static_cast<unsigned char>(word.front()))) color = st.accent();
                else if (keywords.find(" " + std::string(word) + " ") != keywords.npos) color = st.green();
                else if (i < s.size() && s[i] == '(') color = st.cyan();
            } else {
                ++i;
            }
            out += color;
            out += s.substr(start, i - start);
            if (*color) out += st.reset();
        }
        return out;
    }

    std::string inline_text(std::string_view s, std::string base = {}, int depth = 0) const {
        if (depth >= 6) return std::string(s);
        std::string out;
        for (std::size_t i = 0; i < s.size();) {
            const char c = s[i];
            if (c == '\\' && i + 1 < s.size() &&
                std::string_view("*_`~[]#>").find(s[i+1]) != s.npos) {
                out += s[i+1];
                i += 2;
                continue;
            }
            if (c == '[') {
                const auto mid = s.find("](", i+1);
                const auto end = mid == s.npos ? s.npos : s.find(')', mid+2);
                if (end != s.npos && s.find('[', i+1) > mid) {
                    const auto name = s.substr(i+1, mid-i-1);
                    const auto url = s.substr(mid+2, end-mid-2);
                    out += st.cyan();
                    out += name;
                    if (url != name) out += " (" + std::string(url) + ")";
                    out += st.reset() + base;
                    i = end+1;
                    continue;
                }
            }
            if ((c != '*' && c != '_' && c != '`' && c != '~') ||
                (c == '_' && i && ident(s[i-1]))) {
                out += s[i++];
                continue;
            }
            auto start = i+1;
            while (start < s.size() && s[start] == c) ++start;
            const auto marker = s.substr(i, start-i);
            if ((c == '~' && marker.size() != 2) || (c != '`' && marker.size() > 3) ||
                (start < s.size() && c != '`' && s[start] == ' ')) {
                out += marker;
                i = start;
                continue;
            }
            auto end = s.find(marker, start);
            if (c != '`') {
                while (end != s.npos && (s[end-1] == ' ' ||
                       (c == '_' && end+marker.size() < s.size() && ident(s[end+marker.size()]))))
                    end = s.find(marker, end+1);
            }
            if (preview && end == s.npos) end = s.size();
            if (end == s.npos || end == start) {
                if (preview && start == s.size()) break;
                out += marker;
                i = start;
                continue;
            }
            const auto body = s.substr(start, end-start);
            if (c == '`') {
                out += st.cyan();
                out += body;
            } else {
                std::string style;
                if (st.ansi) {
                    if (c == '~') style = "\x1b[9m";
                    else {
                        if (marker.size() >= 2) style += st.bold();
                        if (marker.size() % 2) style += "\x1b[3m";
                    }
                }
                out += style + inline_text(body, base + style, depth+1);
            }
            out += st.reset() + base;
            i = end + marker.size();
        }
        return out;
    }

public:
    explicit ReplyMarkdown(const TerminalStyle& style) : st(style) {}

    // A missing row consumes a fence without adding a blank line.
    std::optional<std::string> line(std::string_view raw, std::size_t cols, bool partial = false) {
        preview = partial;
        const auto clean = terminal_text(raw, true);
        std::string_view s(clean);
        const auto spaces = std::min(s.size(), s.find_first_not_of(" \t"));
        s.remove_prefix(spaces);
        std::size_t run = 0;
        if (s.starts_with('`') || s.starts_with('~'))
            while (run < s.size() && s[run] == s.front()) ++run;
        std::string body;
        std::size_t hanging = 0;
        if (!fence.empty()) {
            if (s.starts_with(fence) && trim_copy(s.substr(run)).empty()) {
                fence.clear();
                return std::nullopt;
            }
            body = std::string(indent + 2, ' ') +
                highlight(std::string_view(clean).substr(std::min(spaces, indent)));
            hanging = indent + 2;
        } else if (partial && !s.empty() && (run == s.size() ||
                   (s.size() <= 6 && s.find_first_not_of('#') == s.npos))) {
            return std::nullopt;
        } else if (run >= 3 && s.find(s.front(), run) == s.npos) {
            fence = s.substr(0, run);
            language = to_lower_ascii(trim_copy(s.substr(run)));
            indent = spaces;
            block_comment = false;
            return std::nullopt;
        } else {
            body.assign(clean, 0, spaces);
            while (s == ">" || s.starts_with("> ")) {
                body += std::string(st.muted()) + "│ " + st.reset();
                s.remove_prefix(std::min<std::size_t>(2, s.size()));
            }
            auto hashes = s.find_first_not_of('#');
            if (hashes >= 1 && hashes <= 6 && s[hashes] == ' ') {
                s.remove_prefix(hashes+1);
                body += st.bold() + inline_text(s, st.bold()) + st.reset();
            } else if (s.size() >= 3 && (s.front() == '-' || s.front() == '*' || s.front() == '_')
                       && s.find_first_not_of(s.front()) == s.npos) {
                body += st.muted();
                for (std::size_t i = 0; i < std::min<std::size_t>(36, cols/2); ++i) body += "─";
                body += st.reset();
            } else {
                const auto digits = s.find_first_not_of("0123456789");
                if (s.starts_with("- ") || s.starts_with("+ ") || s.starts_with("* ")) {
                    s.remove_prefix(2);
                    if (s.starts_with("[ ] ") || s.starts_with("[x] ") || s.starts_with("[X] ")) {
                        body += s[1] == ' ' ? std::string(st.dim()) + "☐ " : std::string(st.green()) + "☑ ";
                        s.remove_prefix(4);
                    } else body += std::string(st.accent()) + "• ";
                    body += st.reset();
                } else if (digits > 0 && digits < s.size() &&
                           (s.substr(digits).starts_with(". ") || s.substr(digits).starts_with(") "))) {
                    body += st.accent();
                    body += s.substr(0, digits+2);
                    body += st.reset();
                    s.remove_prefix(digits+2);
                }
                if (body.size() != spaces) {
                    s.remove_prefix(std::min(s.size(), s.find_first_not_of(" \t")));
                    hanging = styled_cols(body);
                }
                if (s.starts_with('|') && s.ends_with('|') && s.size() > 2 &&
                    s.find("\\|") == s.npos) {
                    const auto count = static_cast<std::size_t>(std::count(s.begin(), s.end(), '|')) - 1;
                    const auto margin = message_margin(cols);
                    const auto width = cols - std::min(cols, margin * 2 + spaces + (margin ? 0 : 1));
                    const bool rule = s.find("---") != s.npos && s.find_first_not_of("| -:") == s.npos;
                    const auto cell = (width > 1 ? (width - 1) / count : 0);
                    const std::string bar = std::string(st.muted()) + "│" + st.reset();
                    if (cell >= 7 && rule) {
                        body += st.muted();
                        for (std::size_t k = 0; k <= cell * count; ++k)
                            body += k % cell ? "─" : "┼";
                        body += st.reset();
                    } else if (rule) return std::nullopt;
                    else {
                        body += bar;
                        s.remove_prefix(1);
                        while (!s.empty()) {
                            const auto split = s.find('|');
                            auto value = inline_text(trim_copy(s.substr(0, split)));
                            body += " " + value;
                            const auto used = styled_cols(value) + 2;
                            body.append(cell >= 7 && cell > used ? cell - used : 1, ' ');
                            body += bar;
                            s.remove_prefix(split + 1);
                        }
                    }
                } else body += inline_text(s);
            }
        }
        return MessageLayout{}.wrap(body, cols, hanging);
    }
};

std::string format_reply(std::string_view text, std::size_t cols, const TerminalStyle& style) {
    ReplyMarkdown md(style);
    std::string result;
    while (!text.empty()) {
        const auto end = text.find('\n');
        if (auto row = md.line(text.substr(0, end), cols)) {
            result += *row;
            if (end != text.npos) result += '\n';
        }
        if (end == text.npos) break;
        text.remove_prefix(end + 1);
    }
    return result;
}

std::string elide(std::string_view s, std::size_t width) {
    if (width == 0) return {};
    if (display_cols(s) <= width) return terminal_text(s);
    return terminal_text(utf8_truncate_cols(s, width - 1)) + "…";
}

std::string placement_label(WorkerPlacement placement) noexcept {
    switch (placement) {
    case WorkerPlacement::os: return "os";
    case WorkerPlacement::p_cores: return "p";
    case WorkerPlacement::e_cores: return "e";
    }
    return "os";
}

WorkerPlacement next_placement(WorkerPlacement placement) noexcept {
    switch (placement) {
    case WorkerPlacement::p_cores: return WorkerPlacement::os;
    case WorkerPlacement::os: return WorkerPlacement::e_cores;
    case WorkerPlacement::e_cores: return WorkerPlacement::p_cores;
    }
    return WorkerPlacement::p_cores;
}

std::string strip_thinking_text(std::string_view raw) {
    std::string out;
    std::size_t pos = 0;
    while (pos < raw.size()) {
        const auto open = raw.find("<think>", pos);
        if (open == std::string_view::npos) {
            out.append(raw.substr(pos));
            break;
        }
        out.append(raw.substr(pos, open - pos));
        const auto close = raw.find("</think>", open + 7);
        if (close == std::string_view::npos) break;
        pos = close + 8;
    }
    return trim_copy(out);
}

std::string make_auto_title(std::string_view first_prompt) {
    const auto clean = trim_copy(terminal_text(first_prompt));
    return clean.empty() ? "Chat" : elide(clean, 42);
}

class ChatUtf8Buffer {
public:
    void feed(std::string_view bytes, std::string& emitted_utf8) {
        pending_.append(bytes);
        std::size_t i = 0;
        while (i < pending_.size()) {
            const auto lead = static_cast<unsigned char>(pending_[i]);
            unsigned count = 0;
            if (lead <= 0x7f) count = 1;
            else if (lead >= 0xc2 && lead <= 0xdf) count = 2;
            else if (lead >= 0xe0 && lead <= 0xef) count = 3;
            else if (lead >= 0xf0 && lead <= 0xf4) count = 4;
            else { emitted_utf8 += "\xef\xbf\xbd"; ++i; continue; }
            if (pending_.size() - i < count) break;
            bool valid = true;
            for (unsigned j = 1; j < count; ++j)
                if ((static_cast<unsigned char>(pending_[i + j]) & 0xc0) != 0x80) valid = false;
            if (count >= 3) {
                const auto second = static_cast<unsigned char>(pending_[i + 1]);
                if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
                    (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) valid = false;
            }
            if (!valid) { emitted_utf8 += "\xef\xbf\xbd"; ++i; continue; }
            emitted_utf8.append(pending_, i, count);
            i += count;
        }
        pending_.erase(0, i);
    }

    void flush(std::string& emitted_utf8) {
        if (!pending_.empty()) {
            emitted_utf8 += "\xef\xbf\xbd";
            pending_.clear();
        }
    }

private:
    std::string pending_;
};

// Persistent session serialization.
std::filesystem::path session_file_path(const std::filesystem::path& dir, std::size_t id) {
    return dir / ("session_" + std::to_string(id) + ".pfchat");
}

bool write_session_file(const std::filesystem::path& dir, const ChatSession& s) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;
    const auto final_path = session_file_path(dir, s.id);
    const auto tmp_path = dir / ("session_" + std::to_string(s.id) + ".tmp");
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        auto write_field = [&](std::string_view key, std::string_view val) {
            out << key << ' ' << val.size() << '\n';
            if (!val.empty()) out.write(val.data(), static_cast<std::streamsize>(val.size()));
            out << '\n';
        };
        out << "PFSESSION 1\n";
        out << "id " << s.id << '\n';
        write_field("title", s.title);
        write_field("created", s.created_at);
        write_field("updated", s.updated_at);
        write_field("system", s.system_prompt);
        write_field("summary", s.summary);
        out << "count " << s.messages.size() << '\n';
        for (const auto& m : s.messages) {
            out << "msg " << m.role << ' ' << m.timestamp.size() << ' ' << m.content.size() << '\n';
            if (!m.timestamp.empty()) out.write(m.timestamp.data(), static_cast<std::streamsize>(m.timestamp.size()));
            if (!m.content.empty()) out.write(m.content.data(), static_cast<std::streamsize>(m.content.size()));
            out << '\n';
        }
        out.close();
        if (!out) return false;
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    // A failed replacement must leave the last good save in place.
    return !ec;
}

std::optional<ChatSession> read_session_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::string header;
    if (!std::getline(in, header) || header != "PFSESSION 1") return std::nullopt;

    constexpr std::size_t max_field = 16u << 20;
    auto read_exact = [&](std::size_t bytes, std::string& dst) -> bool {
        if (bytes > max_field) return false;
        dst.resize(bytes);
        if (bytes > 0 && !in.read(dst.data(), static_cast<std::streamsize>(bytes))) return false;
        return true;
    };
    auto consume_nl = [&]() {
        if (in.peek() == '\n') in.get();
    };
    auto read_tagged = [&](std::string_view expected, std::string& out) -> bool {
        std::string tag;
        std::size_t len = 0;
        if (!(in >> tag >> len) || tag != expected) return false;
        in.get(); // '\n'
        if (!read_exact(len, out)) return false;
        consume_nl();
        return true;
    };

    ChatSession s;
    std::string id_tag;
    if (!(in >> id_tag >> s.id) || id_tag != "id" || s.id == 0) return std::nullopt;
    if (!read_tagged("title", s.title)) return std::nullopt;
    if (!read_tagged("created", s.created_at)) return std::nullopt;
    if (!read_tagged("updated", s.updated_at)) return std::nullopt;
    if (!read_tagged("system", s.system_prompt)) return std::nullopt;
    if (!read_tagged("summary", s.summary)) return std::nullopt;

    std::string count_tag;
    std::size_t msg_count = 0;
    if (!(in >> count_tag >> msg_count) || count_tag != "count" || msg_count > 10000) return std::nullopt;
    for (std::size_t i = 0; i < msg_count; ++i) {
        std::string mtag, role;
        std::size_t ts_len = 0, body_len = 0;
        if (!(in >> mtag >> role >> ts_len >> body_len) || mtag != "msg") return std::nullopt;
        in.get(); // '\n'
        ChatMessage m;
        m.role = std::move(role);
        if (!read_exact(ts_len, m.timestamp)) return std::nullopt;
        if (!read_exact(body_len, m.content)) return std::nullopt;
        consume_nl();
        s.messages.push_back(std::move(m));
    }
    return s;
}

std::filesystem::path default_sessions_dir() {
#ifdef _WIN32
    if (const auto local = _wgetenv(L"LOCALAPPDATA"); local && std::filesystem::path(local).is_absolute())
        return std::filesystem::path(local) / L"Ember" / L"sessions";
    if (const auto profile = _wgetenv(L"USERPROFILE"); profile && std::filesystem::path(profile).is_absolute())
        return std::filesystem::path(profile) / L"AppData" / L"Local" / L"Ember" / L"sessions";
    throw std::runtime_error("Cannot locate your Windows profile. Specify --sessions-dir=DIR.");
#else
    return ".pocketforge/sessions";
#endif
}

std::vector<ChatSession> load_all_sessions(const std::filesystem::path& dir) {
    std::vector<ChatSession> sessions;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return sessions;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".pfchat") continue;
        if (auto s = read_session_file(entry.path())) sessions.push_back(std::move(*s));
    }
    std::sort(sessions.begin(), sessions.end(), [](const ChatSession& a, const ChatSession& b) {
        return a.id < b.id;
    });
    return sessions;
}

struct ChatTokenIds {
    std::optional<std::uint32_t> im_start;
    std::optional<std::uint32_t> im_end;
    bool chatml() const noexcept { return im_start.has_value() && im_end.has_value(); }
};

void append_encoded(const Qwen35Tokenizer& tok, std::string_view text, std::vector<std::uint32_t>& out) {
    if (text.empty()) return;
    const auto ids = tok.encode(text);
    out.insert(out.end(), ids.begin(), ids.end());
}

void append_chatml_block(const Qwen35Tokenizer& tok, const ChatTokenIds& ids,
                         std::string_view role, std::string_view content,
                         std::vector<std::uint32_t>& out, bool close_block) {
    out.push_back(*ids.im_start);
    append_encoded(tok, role, out);
    append_encoded(tok, "\n", out);
    append_encoded(tok, content, out);
    if (close_block) {
        out.push_back(*ids.im_end);
        append_encoded(tok, "\n", out);
    }
}

std::vector<std::uint32_t> build_history_tokens(const Qwen35Tokenizer& tok, const ChatTokenIds& ids,
                                                const ChatSession& s, bool include_trailing_assistant) {
    std::vector<std::uint32_t> tokens;
    std::string sys_combined = s.system_prompt;
    if (!s.summary.empty()) {
        if (!sys_combined.empty()) sys_combined += "\n\n";
        sys_combined += "Conversation summary from earlier turns:\n" + s.summary;
    }

    if (ids.chatml()) {
        if (!sys_combined.empty())
            append_chatml_block(tok, ids, "system", sys_combined, tokens, true);
        for (const auto& m : s.messages)
            append_chatml_block(tok, ids, m.role, m.content, tokens, true);
        if (include_trailing_assistant)
            append_chatml_block(tok, ids, "assistant", "", tokens, false);
        return tokens;
    }

    if (!sys_combined.empty()) append_encoded(tok, "System: " + sys_combined + "\n\n", tokens);
    for (const auto& m : s.messages) {
        append_encoded(tok, m.role == "user" ? "User: " : "Assistant: ", tokens);
        append_encoded(tok, m.content + "\n", tokens);
    }
    if (include_trailing_assistant) append_encoded(tok, "Assistant: ", tokens);
    return tokens;
}

std::vector<std::uint32_t> build_turn_delta_tokens(const Qwen35Tokenizer& tok, const ChatTokenIds& ids,
                                                   std::size_t current_committed, bool need_close_prev,
                                                   const std::string& system_and_summary,
                                                   std::string_view user_text) {
    std::vector<std::uint32_t> tokens;
    if (ids.chatml()) {
        if (need_close_prev) {
            tokens.push_back(*ids.im_end);
            append_encoded(tok, "\n", tokens);
        }
        if (current_committed == 0 && !system_and_summary.empty())
            append_chatml_block(tok, ids, "system", system_and_summary, tokens, true);
        append_chatml_block(tok, ids, "user", user_text, tokens, true);
        append_chatml_block(tok, ids, "assistant", "", tokens, false);
        return tokens;
    }
    if (need_close_prev) append_encoded(tok, "\n", tokens);
    if (current_committed == 0 && !system_and_summary.empty())
        append_encoded(tok, "System: " + system_and_summary + "\n\n", tokens);
    append_encoded(tok, "User: " + std::string(user_text) + "\nAssistant: ", tokens);
    return tokens;
}

std::string format_ctx_bar(std::size_t used, std::size_t cap) {
    constexpr std::size_t width = 20;
    const std::size_t filled = cap ? std::min(width, (used * width) / cap) : 0;
    std::string bar = "[";
    bar.append(filled, '#');
    bar.append(width - filled, '-');
    bar.push_back(']');
    return bar;
}

// Shared by completion, the keyboard guide and /help.
struct SlashCommandDef {
    std::string_view name;
    std::string_view alias;
    std::string_view description;
    bool takes_arg;
    bool requires_arg;
};

constexpr std::array<SlashCommandDef, 20> kSlashCommands{{
    {"/chats",      "/sessions", "List saved chat sessions",                           false, false},
    {"/chunk",      "",          "Set prefill chunk size (1..64)",                     true,  true},
    {"/clear",      "/reset",    "Clear active chat and reset context window",         false, false},
    {"/compact",    "",          "Summarize & compress context window ([focus])",      true,  false},
    {"/context",    "/stats",    "Inspect context usage, workers, and settings",       false, false},
    {"/delete",     "",          "Delete a saved session by ID",                       true,  true},
    {"/exit",       "/quit",     "Save session and exit Ember",                       false, false},
    {"/export",     "",          "Export active session transcript to Markdown",       true,  true},
    {"/help",       "",          "Show slash commands and keyboard shortcuts",         false, false},
    {"/history",    "",          "Print message history in active session ([N])",      true,  false},
    {"/max-tokens", "",          "Set max generated reply tokens per turn",            true,  true},
    {"/new",        "",          "Start a new chat session ([title])",                 true,  false},
    {"/placement",  "",          "Switch CPU core placement live (p | os | e)",        true,  true},
    {"/rename",     "",          "Rename the active chat session",                     true,  true},
    {"/switch",     "/resume",   "Switch to another saved chat session (<id|title>)",  true,  true},
    {"/system",     "",          "View, set, or clear system prompt ([text|off])",     true,  false},
    {"/think",      "",          "Toggle <think> reasoning display ([on|off], ctrl+t)", true,  false},
    {"/timing",     "",          "Toggle per-turn speed metrics footer (on | off)",    true,  true},
    {"/update",     "",          "Check for updates and install the latest Ember",      false, false},
    {"/workers",    "",          "Switch worker thread count live (1..16)",            true,  true},
}};

constexpr std::array<std::pair<std::string_view, std::string_view>, 11> kKeys{{
    {"Alt+Enter", "New line (also Shift+Enter or Ctrl+J). Enter sends"},
    {"/", "Browse commands and arguments"},
    {"Tab", "Complete the selected item"},
    {"Up / Down", "Move between lines, items or history"},
    {"Esc", "Dismiss, clear input or stop generation"},
    {"Ctrl+T", "Show or hide thinking live"},
    {"Shift+Tab", "Cycle CPU placement"},
    {"Ctrl+L", "Redraw the screen"},
    {"Ctrl+V", "Paste text with line breaks"},
    {"Ctrl+C", "Cancel or quit at an empty prompt"},
    {"Ctrl+D", "Save and exit at an empty prompt"},
}};
struct SuggestionItem {
    std::string label;
    std::string description;
    std::string completion;
    bool execute_on_enter = false;
};

std::vector<SuggestionItem> build_suggestions(std::string_view input,
                                              const std::vector<ChatSession>& sessions,
                                              std::size_t active_idx) {
    std::vector<SuggestionItem> out;
    if (input.empty() || input.front() != '/' || input.find('\n') != std::string_view::npos) return out;

    const auto sp = input.find(' ');
    if (sp == std::string_view::npos) {
        for (const auto& cmd : kSlashCommands) {
            const bool name_match = starts_with_icase(cmd.name, input);
            const bool alias_match = !cmd.alias.empty() && starts_with_icase(cmd.alias, input);
            if (!name_match && !alias_match) continue;
            std::string desc(cmd.description);
            if (!cmd.alias.empty() && alias_match && !name_match)
                desc += " (alias " + std::string(cmd.alias) + ")";
            std::string comp(cmd.name);
            if (cmd.takes_arg) comp.push_back(' ');
            out.push_back({std::string(cmd.name), std::move(desc), std::move(comp), !cmd.requires_arg});
        }
        return out;
    }

    const std::string cmd = to_lower_ascii(input.substr(0, sp));
    const std::string arg_raw(input.substr(sp + 1));
    const std::string arg = trim_copy(arg_raw);

    auto add_opt = [&](std::string_view val, std::string_view desc) {
        if (!arg.empty() && !starts_with_icase(val, arg)) return;
        out.push_back({std::string(val), std::string(desc),
                       std::string(input.substr(0, sp + 1)) + std::string(val), true});
    };

    if (cmd == "/placement") {
        add_opt("p",  "Pin workers to Intel P-cores class (fastest)");
        add_opt("os", "Let Windows OS scheduler place workers");
        add_opt("e",  "Pin workers to Intel E-cores class");
    } else if (cmd == "/think" || cmd == "/timing") {
        add_opt("on",  "Enable display");
        add_opt("off", "Disable display");
    } else if (cmd == "/chunk") {
        add_opt("64", "Default fast prefill batch (64 tokens)");
        add_opt("32", "Balanced 32-token prefill batch");
        add_opt("16", "Smaller 16-token prefill batch");
        add_opt("1",  "Token-by-token reference prefill");
    } else if (cmd == "/switch" || cmd == "/resume" || cmd == "/delete") {
        for (std::size_t i = 0; i < sessions.size(); ++i) {
            const auto& s = sessions[i];
            const std::string sid = std::to_string(s.id);
            if (!arg.empty() && !starts_with_icase(sid, arg) && !contains_icase(s.title, arg)) continue;
            std::string label = "#" + sid;
            std::string desc = "\"" + s.title + "\" · " + std::to_string(s.messages.size() / 2) + " turns";
            if (!s.summary.empty()) desc += " · compacted";
            if (i == active_idx) desc += " · active";
            out.push_back({std::move(label), std::move(desc),
                           std::string(input.substr(0, sp + 1)) + sid, true});
        }
    }
    return out;
}

// Windows console input and synchronized VT frames, with a plain text fallback.
#ifdef _WIN32
// Use only the installed helper, never a script from the user's working directory.
class ReleaseCheck {
    std::filesystem::path directory_;
    HANDLE pending_ = nullptr;

    HANDLE launch(bool check_only) const {
        wchar_t system[MAX_PATH];
        const auto size = GetSystemDirectoryW(system, MAX_PATH);
        if (!size || size >= MAX_PATH) return nullptr;
        const auto shell = std::filesystem::path(system) / L"WindowsPowerShell\\v1.0\\powershell.exe";
        auto command = L"\"" + shell.wstring() +
            L"\" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
            (directory_ / L"install.ps1").wstring() + L"\" -CurrentVersion ";
        command += std::filesystem::path(ember_version).wstring();
        command += check_only ? L" -CheckOnly" : L" -ParentId " + std::to_wstring(GetCurrentProcessId());
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION child{};
        if (!CreateProcessW(shell.c_str(), command.data(), nullptr, nullptr, FALSE,
                            check_only ? CREATE_NO_WINDOW : 0, nullptr, directory_.c_str(), &startup, &child))
            return nullptr;
        CloseHandle(child.hThread);
        return child.hProcess;
    }

public:
    std::string available;

    void start() {
        const auto local = _wgetenv(L"LOCALAPPDATA");
        if (!local || !*local) return;
        const auto dir = std::filesystem::path(local) / L"Programs\\Ember";
        wchar_t exe[32768];
        const auto size = GetModuleFileNameW(nullptr, exe, 32768);
        std::error_code error;
        if (!size || size >= 32768 || !std::filesystem::equivalent(exe, dir / L"ember.exe", error) ||
            !std::filesystem::is_regular_file(dir / L"install.ps1", error)) return;
        directory_ = dir;
        if (!std::getenv("EMBER_NO_UPDATE_CHECK")) pending_ = launch(true);
    }

    ~ReleaseCheck() { if (pending_) CloseHandle(pending_); }

    bool completed(HANDLE input) {
        if (!pending_) return false;
        HANDLE events[]{pending_, input};
        if (WaitForMultipleObjects(2, events, FALSE, INFINITE) != WAIT_OBJECT_0) return false;
        DWORD result = 1;
        GetExitCodeProcess(pending_, &result);
        CloseHandle(pending_);
        pending_ = nullptr;
        if (result == 10) {
            std::string tag;
            std::ifstream file(directory_ / L"latest.txt");
            if (file >> std::setw(33) >> tag && tag.size() <= 32 &&
                tag.find_first_not_of("0123456789.") == std::string::npos) available = tag;
        }
        return true;
    }

    bool installed() const { return !directory_.empty(); }

    DWORD install() {
        if (pending_) {
            CloseHandle(pending_);
            pending_ = nullptr;
        }
        const auto process = launch(false);
        if (!process) return 1;
        DWORD result = 1;
        WaitForSingleObject(process, INFINITE);
        GetExitCodeProcess(process, &result);
        CloseHandle(process);
        if (result == 0) available.clear();
        return result;
    }
};
#endif

class ChatTerminal {
public:
#ifdef _WIN32
    ReleaseCheck updates;
#endif
    ChatTerminal(const TerminalStyle& style, ChatCliConfig& cfg,
           const std::vector<ChatSession>& sessions, std::size_t& active_idx,
           const DecoderEngine& decoder, bool chatml)
        : st_(style), cfg_(cfg), sessions_(sessions), active_idx_(active_idx), decoder_(decoder), chatml_(chatml) {
#ifdef _WIN32
        if (interactive()) {
            HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
            updates.start();
            if (hIn != INVALID_HANDLE_VALUE && GetConsoleMode(hIn, &orig_in_mode_) != 0) {
                have_orig_in_mode_ = true;
                DWORD m = orig_in_mode_;
                m &= ~static_cast<DWORD>(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT);
                m |= ENABLE_PROCESSED_INPUT | ENABLE_WINDOW_INPUT | ENABLE_EXTENDED_FLAGS;
                SetConsoleMode(hIn, m);
            }
        }
#endif
    }

    ~ChatTerminal() {
#ifdef _WIN32
        if (have_orig_in_mode_) {
            HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
            if (hIn != INVALID_HANDLE_VALUE) SetConsoleMode(hIn, orig_in_mode_);
        }
#endif
        if (interactive()) {
            std::cout << "\x1b[?2026l\x1b[?25h\x1b[0m";
            std::cout.flush();
        }
    }

    bool interactive() const noexcept { return st_.interactive_tui; }

    std::size_t term_cols() const noexcept {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi{};
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &csbi)) {
            const int w = csbi.srWindow.Right - csbi.srWindow.Left + 1;
            if (w > 0) return static_cast<std::size_t>(w);
        }
#endif
        return 100;
    }

    std::size_t term_rows() const noexcept {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO csbi{};
        HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
        if (h != INVALID_HANDLE_VALUE && GetConsoleScreenBufferInfo(h, &csbi)) {
            const int rows = csbi.srWindow.Bottom - csbi.srWindow.Top + 1;
            if (rows > 0) return static_cast<std::size_t>(rows);
        }
#endif
        return 30;
    }

    void append_stdout(std::string_view text) {
        if (text.empty()) return;
        std::cout.write(text.data(), static_cast<std::streamsize>(text.size()));
    }

    std::string take_erase_temp_seq() {
        if (!interactive() || !temp_active_) return {};
        const std::size_t cur_cols = term_cols();
        std::size_t up_rows = 0;
        for (std::size_t i = 0; i < temp_cursor_line_ && i < temp_line_cols_.size(); ++i) {
            const std::size_t len = temp_line_cols_[i];
            up_rows += (len == 0) ? 1 : ((len + cur_cols - 1) / cur_cols);
        }
        if (cur_cols > 0 && temp_cursor_col_ > 0) {
            up_rows += temp_cursor_col_ / cur_cols;
        }
        std::string seq;
        if (up_rows > 0)
            seq += "\x1b[" + std::to_string(up_rows) + "A";
        seq += "\r\x1b[J";
        temp_line_cols_.clear();
        temp_cursor_line_ = 0;
        temp_cursor_col_ = 0;
        temp_active_ = false;
        return seq;
    }

    void clear_temp() {
        const std::string seq = take_erase_temp_seq();
        if (!seq.empty()) {
            std::string frame = "\x1b[?2026h\x1b[?25l" + seq + "\x1b[?25h\x1b[?2026l";
            append_stdout(frame);
            std::cout.flush();
        }
    }

    void print_permanent(std::string_view text) {
        if (interactive()) {
            std::string frame = "\x1b[?2026h\x1b[?25l" + take_erase_temp_seq();
            frame.append(text);
            frame += "\x1b[?25h\x1b[?2026l";
            append_stdout(frame);
            std::cout.flush();
        } else {
            std::cerr.write(text.data(), static_cast<std::streamsize>(text.size()));
            std::cerr.flush();
        }
    }

    void clear_and_print_banner(double setup_ms, bool chatml) {
        const auto model = terminal_text(cfg_.model_path.stem().string());
        if (!interactive()) {
            std::cerr << "Ember  |  " << model << "  |  session #" << sessions_[active_idx_].id
                      << "  |  " << (chatml ? "ChatML" : "raw") << "  |  /help for commands\n";
            return;
        }
        clear_temp();
        const auto width = std::max<std::size_t>(2, term_cols()) - 1;
        const bool logo = width >= 50 && term_rows() >= 12;
        const auto room = width - (logo ? 16 : 0);
        std::ostringstream info, out;
        info << "Local CPU  ·  " << (chatml ? "ChatML" : "Raw");
        if (!cfg_.repacked_path.empty()) info << "  ·  R8";
        if (setup_ms > 0) info << "  ·  " << std::fixed << std::setprecision(0) << setup_ms << " ms setup";
        out << "\x1b[2J\x1b[H";
        // Keep each flame row 16 cells wide, including the gap before the text.
        if (logo) {
            out << st_.accent() << "       ▄        \n"
                << st_.flame() << "    ▄  ██▄      " << st_.reset();
        }
        out << st_.accent_bold() << elide("Ember", room) << st_.reset();
        if (room >= 26) out << st_.dim() << " v" << ember_version << st_.reset();
        if (room >= 15) out << st_.green() << "   ● ready" << st_.reset();
        out << '\n';
        if (logo) out << st_.flame() << "    ██" << st_.accent() << "███" << st_.flame() << "█▄ ▄   " << st_.reset();
        out << st_.bold() << elide(model, room) << st_.reset() << '\n';
        if (logo) out << st_.flame() << "   ▐█" << st_.accent() << "██" << st_.glow() << "▄█"
                      << st_.accent() << "██" << st_.flame() << "█▌   " << st_.reset();
        if (term_rows() >= 9) out << st_.dim() << elide(info.str(), room) << st_.reset() << '\n';
        if (logo) out << st_.flame() << "    ▀" << st_.accent() << "█" << st_.glow() << "▀██▀"
                      << st_.accent() << "█" << st_.flame() << "▀    " << st_.reset() << '\n';
        if (term_rows() >= 10) out << '\n';
        append_stdout(out.str());
        std::cout.flush();
    }

    void begin_user_turn(std::string_view user_text) {
        if (!interactive()) return;
        std::string frame = "\x1b[?2026h\x1b[?25l" + take_erase_temp_seq();
        frame += std::string(st_.cyan()) + "  › You" + st_.reset() + "\n" +
                 format_message(user_text, term_cols()) + "\n\n";
        spinner_tick_ = 0;
        spinner_label_ = "Reading prompt";
        frame += build_status_line_seq();
        frame += "\x1b[?2026l";
        append_stdout(frame);
        std::cout.flush();
    }

    void clear_generating_banner() {
        if (!interactive() || !temp_active_) return;
        std::string frame = "\x1b[?2026h\x1b[?25l" + take_erase_temp_seq() + "\x1b[?2026l";
        append_stdout(frame);
        std::cout.flush();
    }

    void finish_assistant_turn(bool printed_output) {
        if (!interactive()) return;
        std::string frame = "\x1b[?2026h" + take_erase_temp_seq() + st_.reset();
        if (printed_output) frame += "\n";
        frame += "\n\x1b[?25h\x1b[?2026l";
        append_stdout(frame);
        std::cout.flush();
    }

    void render_think_temp(std::string_view think_text, bool advance_spinner = true,
                           std::string_view label = "Generating...") {
        if (!interactive()) return;
        if (advance_spinner) ++spinner_tick_;
        spinner_label_ = label;

        std::vector<DockLine> lines;
        const std::size_t cols = term_cols();
        const std::size_t wrap_w = cols > 4 ? cols - 2 : cols;
        if (cfg_.show_thinking && !think_text.empty() && term_rows() >= 7) {
            std::istringstream body(format_reply(think_text, cols, TerminalStyle{}));
            std::vector<std::string> wrapped;
            for (std::string line; std::getline(body, line); ) wrapped.push_back(std::move(line));
            const std::size_t rows = term_rows();
            const std::size_t max_body = rows > 6 ? rows - 6 : 0;
            bool trimmed_top = false;
            if (wrapped.size() > max_body) {
                wrapped.erase(wrapped.begin(),
                              wrapped.begin() + static_cast<std::ptrdiff_t>(wrapped.size() - max_body));
                trimmed_top = true;
            }
            const std::string header = utf8_truncate_cols(
                trimmed_top ? "  Thinking  ·  latest lines" : "  Thinking",
                wrap_w);
            lines.push_back({std::string(st_.dim()) + header + st_.reset(), display_cols(header)});
            lines.push_back({"", 0});
            for (const auto& wl : wrapped) {
                if (wl.empty()) {
                    lines.push_back({"", 0});
                } else {
                    lines.push_back({std::string(st_.dim()) + wl + st_.reset(), display_cols(wl)});
                }
            }
            lines.push_back({"", 0});
        }
        lines.push_back(build_status_dock_line());

        std::string frame = "\x1b[?2026h\x1b[?25l" + take_erase_temp_seq();
        temp_line_cols_.clear();
        temp_line_cols_.reserve(lines.size());
        for (std::size_t i = 0; i < lines.size(); ++i) {
            frame += lines[i].text;
            temp_line_cols_.push_back(lines[i].cols);
            if (i + 1 < lines.size()) frame += "\n";
        }
        frame += "\x1b[?2026l";
        append_stdout(frame);
        std::cout.flush();
        temp_cursor_line_ = lines.size() - 1;
        temp_cursor_col_ = lines.back().cols;
        temp_active_ = true;
    }

    // Only the unfinished source line is provisional. A later token can
    // close an inline span, change a number into a list, or complete a fence.
    void render_reply(std::string_view committed, std::string_view preview) {
        std::string frame = "\x1b[?2026h" + take_erase_temp_seq();
        frame += committed;
        if (!preview.empty()) {
            const auto limit = std::max<std::size_t>(1, term_rows() / 2);
            auto rows = static_cast<std::size_t>(std::count(preview.begin(), preview.end(), '\n')) + 1;
            while (rows > limit) {
                preview.remove_prefix(preview.find('\n') + 1);
                --rows;
            }
            frame += preview;
            frame += st_.reset();
            for (;;) {
                const auto end = preview.find('\n');
                temp_line_cols_.push_back(styled_cols(preview.substr(0, end)));
                if (end == preview.npos) break;
                preview.remove_prefix(end + 1);
            }
            temp_cursor_line_ = temp_line_cols_.size() - 1;
            temp_cursor_col_ = temp_line_cols_.back();
            temp_active_ = true;
        }
        frame += "\x1b[?2026l";
        append_stdout(frame);
        std::cout.flush();
    }

    void tick_generating_spinner(std::string_view label = "Generating...") {
        render_think_temp({}, true, label);
    }

    bool poll_cancel_input(std::atomic_bool& cancel_requested, bool* toggled_think = nullptr) {
#ifdef _WIN32
        if (!interactive()) return cancel_requested.load();
        HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
        if (hIn == INVALID_HANDLE_VALUE) return cancel_requested.load();
        DWORD avail = 0;
        while (GetNumberOfConsoleInputEvents(hIn, &avail) && avail > 0) {
            INPUT_RECORD rec{};
            DWORD read_count = 0;
            if (!ReadConsoleInputW(hIn, &rec, 1, &read_count) || read_count == 0) break;
            if (rec.EventType == KEY_EVENT && rec.Event.KeyEvent.bKeyDown) {
                const auto& ke = rec.Event.KeyEvent;
                const bool ctrl = (ke.dwControlKeyState & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
                if (ke.wVirtualKeyCode == VK_ESCAPE || (ctrl && ke.wVirtualKeyCode == 'C')) {
                    cancel_requested = true;
                } else if (ctrl && ke.wVirtualKeyCode == 'T') {
                    cfg_.show_thinking = !cfg_.show_thinking;
                    if (toggled_think) *toggled_think = true;
                }
            }
        }
#else
        (void)cancel_requested;
        (void)toggled_think;
#endif
        return cancel_requested.load();
    }

    enum class ReadAction {
        submit_line,
        cycle_placement,
        exit_cli,
        eof,
    };

    ReadAction read_command_or_prompt(std::string& out_line, DecoderEngine& live_decoder,
                                      bool show_welcome_hint, bool& shortcuts_open) {
        if (!interactive()) {
            if (st_.tty_in) std::cerr << "  #" << sessions_[active_idx_].id << " > " << std::flush;
            if (!std::getline(std::cin, out_line)) return ReadAction::eof;
            if (!out_line.empty() && out_line.back() == '\r') out_line.pop_back();
            return ReadAction::submit_line;
        }

#ifdef _WIN32
        HANDLE hIn = GetStdHandle(STD_INPUT_HANDLE);
        DWORD prev_mode = 0;
        const bool have_mode = (hIn != INVALID_HANDLE_VALUE && GetConsoleMode(hIn, &prev_mode) != 0);
        if (have_mode) {
            DWORD raw_mode = prev_mode;
            raw_mode &= ~static_cast<DWORD>(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT);
            raw_mode |= ENABLE_WINDOW_INPUT | ENABLE_EXTENDED_FLAGS;
            SetConsoleMode(hIn, raw_mode);
        }
        struct ModeRestore {
            HANDLE h;
            DWORD mode;
            bool active;
            ~ModeRestore() {
                if (active) SetConsoleMode(h, mode);
            }
        } restore{hIn, prev_mode, have_mode};

        std::string buf;
        std::size_t cursor = 0;
        std::size_t selected_idx = 0;
        bool popup_dismissed = false;
        std::size_t hist_pos = input_history_.size();
        std::string saved_draft;
        int shortcuts_tab = 0;
        std::size_t help_index = 0;
        bool navigated = false;
        wchar_t high_surrogate = 0;

        auto refresh = [&]() {
            const auto sugs = (!shortcuts_open && !popup_dismissed)
                ? build_suggestions(buf, sessions_, active_idx_)
                : std::vector<SuggestionItem>{};
            if (selected_idx >= sugs.size()) selected_idx = sugs.empty() ? 0 : sugs.size() - 1;
            render_idle_dock(buf, cursor, sugs, selected_idx, show_welcome_hint, shortcuts_open, shortcuts_tab, help_index);
        };

        refresh();

        for (;;) {
            if (updates.completed(hIn)) {
                refresh();
                continue;
            }
            INPUT_RECORD rec{};
            DWORD read_count = 0;
            if (!ReadConsoleInputW(hIn, &rec, 1, &read_count) || read_count == 0) {
                clear_temp();
                return ReadAction::eof;
            }
            if (rec.EventType == WINDOW_BUFFER_SIZE_EVENT) {
                // Coalesce rapid zoom/resize bursts (e.g. Ctrl+Mouse Scroll) before redrawing.
                Sleep(15);
                DWORD extra = 0;
                while (GetNumberOfConsoleInputEvents(hIn, &extra) && extra > 0) {
                    INPUT_RECORD peek_rec{};
                    DWORD peeked = 0;
                    if (!PeekConsoleInputW(hIn, &peek_rec, 1, &peeked) || peeked == 0) break;
                    if (peek_rec.EventType != WINDOW_BUFFER_SIZE_EVENT) break;
                    ReadConsoleInputW(hIn, &peek_rec, 1, &peeked);
                }
                refresh();
                continue;
            }
            if (rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) continue;

            const auto& ke = rec.Event.KeyEvent;
            const WORD vk = ke.wVirtualKeyCode;
            const DWORD mods = ke.dwControlKeyState;
            const bool ctrl = (mods & (LEFT_CTRL_PRESSED | RIGHT_CTRL_PRESSED)) != 0;
            const bool shift = (mods & SHIFT_PRESSED) != 0;
            const bool alt = (mods & (LEFT_ALT_PRESSED | RIGHT_ALT_PRESSED)) != 0;

            auto sugs = (!shortcuts_open && !popup_dismissed)
                ? build_suggestions(buf, sessions_, active_idx_)
                : std::vector<SuggestionItem>{};
            if (selected_idx >= sugs.size()) selected_idx = sugs.empty() ? 0 : sugs.size() - 1;

            const bool picked = navigated;
            if (vk != VK_UP && vk != VK_DOWN) navigated = false;
            if (ctrl && vk == 'C') {
                high_surrogate = 0;
                if (shortcuts_open) {
                    shortcuts_open = false;
                    refresh();
                    continue;
                }
                if (!buf.empty()) {
                    buf.clear();
                    cursor = 0;
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                    continue;
                }
                clear_temp();
                return ReadAction::exit_cli;
            }
            if (ctrl && vk == 'D' && buf.empty()) {
                clear_temp();
                return ReadAction::exit_cli;
            }
            if (ctrl && vk == 'L') {
                clear_and_print_banner(0.0, chatml_);
                refresh();
                continue;
            }
            if (shift && vk == VK_TAB) {
                const auto next_p = next_placement(live_decoder.kernels().placement);
                live_decoder.set_workers(live_decoder.kernels().workers, next_p);
                refresh();
                continue;
            }
            if (ctrl && vk == 'T') {
                cfg_.show_thinking = !cfg_.show_thinking;
                refresh();
                continue;
            }
            if (vk == VK_ESCAPE) {
                high_surrogate = 0;
                if (shortcuts_open) {
                    shortcuts_open = false;
                } else if (!sugs.empty()) {
                    popup_dismissed = true;
                } else if (!buf.empty()) {
                    buf.clear();
                    cursor = 0;
                    popup_dismissed = false;
                    selected_idx = 0;
                }
                refresh();
                continue;
            }

            if (shortcuts_open) {
                if (vk == VK_LEFT || vk == VK_RIGHT || vk == VK_TAB) {
                    shortcuts_tab = 1 - shortcuts_tab;
                    help_index = 0;
                    refresh();
                    continue;
                }
                if (vk == VK_UP || vk == VK_DOWN) {
                    const auto count = shortcuts_tab ? kSlashCommands.size() : kKeys.size();
                    help_index = (help_index + (vk == VK_UP ? count - 1 : 1)) % count;
                    refresh();
                    continue;
                }
                if (vk == VK_RETURN && shortcuts_tab) {
                    const auto& c = kSlashCommands[help_index];
                    buf = std::string(c.name) + (c.takes_arg ? " " : "");
                    cursor = buf.size();
                    selected_idx = 0;
                    popup_dismissed = false;
                } else if (ke.uChar.UnicodeChar != L'?' && vk != VK_RETURN) {
                    continue;
                }
                shortcuts_open = false;
                refresh();
                continue;
            }

            if (vk == VK_TAB) {
                if (!sugs.empty() && selected_idx < sugs.size()) {
                    buf = sugs[selected_idx].completion;
                    cursor = buf.size();
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
                continue;
            }

            if ((vk == VK_RETURN && (shift || alt)) || (ctrl && vk == 'J') || ke.uChar.UnicodeChar == L'\n') {
                buf.insert(cursor, 1, '\n');
                ++cursor;
                popup_dismissed = true;
                selected_idx = 0;
                refresh();
                continue;
            }
            if (vk == VK_RETURN) {
                // Enter submits a typed value verbatim. Only explicit navigation selects an alternative.
                if (!sugs.empty() && (buf.find(' ') == std::string::npos || picked)) {
                    const auto& sel = sugs[selected_idx];
                    if (sel.execute_on_enter && !starts_with_icase(sel.completion, "/delete ") &&
                        (sel.label != "/clear" || picked || to_lower_ascii(buf) == "/clear" || to_lower_ascii(buf) == "/reset")) {
                        out_line = trim_copy(sel.completion);
                        if (!out_line.empty()) input_history_.push_back(out_line);
                        clear_temp();
                        return ReadAction::submit_line;
                    }
                    // Command requires an argument and user hasn't finished typing it yet.
                    buf = sel.completion;
                    cursor = buf.size();
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                    continue;
                }
                out_line = buf;
                if (!trim_copy(out_line).empty()) input_history_.push_back(trim_copy(out_line));
                clear_temp();
                return ReadAction::submit_line;
            }

            if ((vk == VK_UP || vk == VK_DOWN) && sugs.empty()) {
                const bool up = vk == VK_UP;
                if (up ? input_row_ > 0 : input_row_ + 1 < input_rows_.size()) {
                    const auto& row = input_rows_[input_row_];
                    const auto index = up ? input_row_ - 1 : input_row_ + 1;
                    const auto& target = input_rows_[index];
                    const auto col = display_cols(std::string_view(buf).substr(row.start, cursor - row.start));
                    cursor = target.start + utf8_truncate_cols(
                        std::string_view(buf).substr(target.start, target.length), col).size();
                    // A soft wrap shares its end offset with the next row.
                    if (cursor > target.start && index + 1 < input_rows_.size() &&
                        cursor == input_rows_[index + 1].start)
                        cursor = utf8_prev_boundary(buf, cursor);
                    refresh();
                    continue;
                }
            }
            if (vk == VK_UP) {
                if (!sugs.empty()) {
                    navigated = true;
                    selected_idx = (selected_idx == 0) ? sugs.size() - 1 : selected_idx - 1;
                    refresh();
                } else if (!input_history_.empty() && hist_pos > 0) {
                    if (hist_pos == input_history_.size()) saved_draft = buf;
                    --hist_pos;
                    buf = input_history_[hist_pos];
                    cursor = buf.size();
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
                continue;
            }
            if (vk == VK_DOWN) {
                if (!sugs.empty()) {
                    navigated = true;
                    selected_idx = (selected_idx + 1) % sugs.size();
                    refresh();
                } else if (hist_pos < input_history_.size()) {
                    ++hist_pos;
                    buf = (hist_pos == input_history_.size()) ? saved_draft : input_history_[hist_pos];
                    cursor = buf.size();
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
                continue;
            }

            if (vk == VK_LEFT) {
                cursor = utf8_prev_boundary(buf, cursor);
                refresh();
                continue;
            }
            if (vk == VK_RIGHT) {
                cursor = utf8_next_boundary(buf, cursor);
                refresh();
                continue;
            }
            if (vk == VK_HOME || (ctrl && vk == 'A')) {
                cursor = 0;
                refresh();
                continue;
            }
            if (vk == VK_END || (ctrl && vk == 'E')) {
                cursor = buf.size();
                refresh();
                continue;
            }
            if (ctrl && vk == 'U') {
                buf.erase(0, cursor);
                cursor = 0;
                popup_dismissed = false;
                selected_idx = 0;
                refresh();
                continue;
            }
            if ((vk == VK_BACK && ctrl) || (ctrl && vk == 'W')) {
                std::size_t prev = cursor;
                while (prev > 0 && buf[prev - 1] == ' ') --prev;
                while (prev > 0 && buf[prev - 1] != ' ') --prev;
                buf.erase(prev, cursor - prev);
                cursor = prev;
                popup_dismissed = false;
                selected_idx = 0;
                refresh();
                continue;
            }
            if (vk == VK_BACK) {
                if (cursor > 0) {
                    const std::size_t prev = utf8_prev_boundary(buf, cursor);
                    buf.erase(prev, cursor - prev);
                    cursor = prev;
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
                continue;
            }
            if (vk == VK_DELETE) {
                if (cursor < buf.size()) {
                    const std::size_t next = utf8_next_boundary(buf, cursor);
                    buf.erase(cursor, next - cursor);
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
                continue;
            }
            if (ctrl && vk == 'V') {
                if (OpenClipboard(nullptr)) {
                    HANDLE hData = GetClipboardData(CF_UNICODETEXT);
                    if (hData) {
                        const wchar_t* wtext = static_cast<const wchar_t*>(GlobalLock(hData));
                        if (wtext) {
                            const int bytes = WideCharToMultiByte(CP_UTF8, 0, wtext, -1, nullptr, 0, nullptr, nullptr);
                            if (bytes > 1) {
                                std::string pasted(static_cast<std::size_t>(bytes - 1), '\0');
                                WideCharToMultiByte(CP_UTF8, 0, wtext, lstrlenW(wtext), pasted.data(), bytes - 1, nullptr, nullptr);
                                std::size_t n = 0;
                                for (std::size_t i = 0; i < pasted.size(); ++i) {
                                    char ch = pasted[i];
                                    if (ch == '\r') {
                                        if (i + 1 < pasted.size() && pasted[i + 1] == '\n') ++i;
                                        ch = '\n';
                                    }
                                    pasted[n++] = ch == '\t' ? ' ' : ch;
                                }
                                pasted.resize(n);
                                pasted = terminal_text(pasted, true);
                                buf.insert(cursor, pasted);
                                cursor += pasted.size();
                                popup_dismissed = false;
                                selected_idx = 0;
                                shortcuts_open = false;
                            }
                            GlobalUnlock(hData);
                        }
                    }
                    CloseClipboard();
                    refresh();
                }
                continue;
            }

            // Regular Unicode text input (including surrogate pairs).
            const wchar_t wc = ke.uChar.UnicodeChar;
            if (wc >= 0x20 && (!ctrl || alt)) {
                std::string utf8_ch;
                if (wc >= 0xD800 && wc <= 0xDBFF) {
                    high_surrogate = wc;
                    continue;
                }
                if (wc >= 0xDC00 && wc <= 0xDFFF && high_surrogate != 0) {
                    const wchar_t pair[2] = {high_surrogate, wc};
                    high_surrogate = 0;
                    char out_u8[8]{};
                    const int len = WideCharToMultiByte(CP_UTF8, 0, pair, 2, out_u8, sizeof(out_u8), nullptr, nullptr);
                    if (len > 0) utf8_ch.assign(out_u8, static_cast<std::size_t>(len));
                } else {
                    high_surrogate = 0;
                    char out_u8[8]{};
                    const int len = WideCharToMultiByte(CP_UTF8, 0, &wc, 1, out_u8, sizeof(out_u8), nullptr, nullptr);
                    if (len > 0) utf8_ch.assign(out_u8, static_cast<std::size_t>(len));
                }
                if (utf8_ch == "?" && buf.empty()) {
                    shortcuts_open = !shortcuts_open;
                    refresh();
                    continue;
                }
                if (!utf8_ch.empty()) {
                    shortcuts_open = false;
                    buf.insert(cursor, utf8_ch);
                    cursor += utf8_ch.size();
                    popup_dismissed = false;
                    selected_idx = 0;
                    refresh();
                }
            }
        }
#else
        (void)live_decoder;
        (void)show_welcome_hint;
        (void)shortcuts_open;
        return ReadAction::eof;
#endif
    }

private:
    struct InputRow { std::size_t start, length; };
    std::vector<InputRow> input_rows_;
    std::size_t input_row_ = 0;

    void layout_input(std::string_view buf, std::size_t cursor, std::size_t room) {
        input_rows_.clear();
        std::size_t start = 0, used = 0;
        auto finish = [&](std::size_t end) {
            if (start <= cursor) input_row_ = input_rows_.size();
            input_rows_.push_back({start, end - start});
            used = 0;
        };
        for (std::size_t i = 0; i < buf.size();) {
            const auto next = utf8_next_boundary(buf, i);
            if (buf[i] == '\n') {
                finish(i);
                start = next;
            } else {
                const auto cells = cell_width(buf.substr(i, next - i));
                if (used && used + cells > room) {
                    finish(i);
                    start = i;
                }
                used += cells;
            }
            i = next;
        }
        if (used >= room) {
            finish(buf.size());
            start = buf.size();
        }
        finish(buf.size());
    }

    struct DockLine {
        std::string text;
        std::size_t cols = 0;
    };

    DockLine session_line(std::size_t width) const {
        const auto& active = sessions_[active_idx_];
        const auto used = decoder_.committed_length();
        const auto pct = used * 100 / cfg_.capacity;
        auto number = "#" + std::to_string(active.id);
        std::string status = std::to_string(pct) + "%";
        if (width >= 32) status = "ctx " + std::to_string(used) + "/" + std::to_string(cfg_.capacity);
        const std::size_t ticks = width >= 54 ? 10 : 0;
        const auto meter = ticks ? ticks + 2 : 0;
        const auto right = status.size() + meter;
        if (width < right + number.size() + 4) return {elide(number, width), std::min(width, number.size())};
        const auto left = width - right - 2;
        auto name = elide(number + "  " + active.title, left);
        std::string row = std::string(st_.cyan()) + name + st_.reset() + " ";
        row += st_.muted();
        for (auto i = display_cols(name); i < left; ++i) row += "─";
        row += " ";
        const auto ink = pct >= 95 ? st_.red() : pct >= 80 ? st_.yellow() : st_.cyan();
        if (ticks) {
            row += ink;
            for (std::size_t i = 0; i < ticks; ++i) {
                if (i == pct * ticks / 100) row += st_.muted();
                row += i < pct * ticks / 100 ? "█" : "░";
            }
            row += "  ";
        }
        return {row + ink + status + st_.reset(), width};
    }

    DockLine footer(std::size_t width, std::string hint) const {
        const auto& kernels = decoder_.kernels();
        const auto* pool = decoder_.thread_pool();
        auto cpu = pool && pool->affinity_applied() ? placement_label(kernels.placement) : "os";
        cpu = cpu == "p" ? "P-cores" : cpu == "e" ? "E-cores" : "OS";
        std::string runtime = cpu + " · " + std::to_string(kernels.workers) +
            (kernels.workers == 1 ? " worker" : " workers") +
            (cfg_.show_thinking ? " · think on" : " · think off");
        if (display_cols(hint) + display_cols(runtime) + 2 > width)
            runtime = cpu + (cfg_.show_thinking ? " · think on" : " · think off");
        const auto right = display_cols(runtime);
        if (width < right + 6) return {std::string(st_.dim()) + elide(hint, width) + st_.reset(), width};
        hint = elide(hint, width - right - 2);
        auto row = std::string(st_.dim()) + hint + std::string(width - right - display_cols(hint), ' ');
        return {row + runtime + st_.reset(), width};
    }
    DockLine build_status_dock_line() const {
        constexpr std::array<const char*, 10> kFrames{{
            "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8", "\xe2\xa0\xbc",
            "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7", "\xe2\xa0\x87", "\xe2\xa0\x8f"
        }};
        const char* spin = kFrames[spinner_tick_ % kFrames.size()];
        const auto width = std::max<std::size_t>(2, term_cols()) - 1;
        const std::string hint = width < 55 ? "   Esc stop" :
            (cfg_.show_thinking ? "   Esc stop   Ctrl+T hide thinking" : "   Esc stop   Ctrl+T show thinking");
        auto label = elide(std::string(spin) + " " + spinner_label_, width);
        auto tail = display_cols(label) + display_cols(hint) <= width ? hint : "";
        return {std::string(st_.accent()) + label + st_.dim() + tail + st_.reset(), display_cols(label + tail)};
    }

    std::string build_status_line_seq() {
        DockLine dl = build_status_dock_line();
        temp_line_cols_ = {dl.cols};
        temp_cursor_line_ = 0;
        temp_cursor_col_ = dl.cols;
        temp_active_ = true;
        return dl.text;
    }

    void render_idle_dock(std::string_view buf, std::size_t cursor,
                          const std::vector<SuggestionItem>& sugs, std::size_t selected_idx,
                          bool show_placeholder, bool shortcuts_open, int shortcuts_tab, std::size_t help_index) {
        const auto erase_seq = take_erase_temp_seq();
        const auto width = std::max<std::size_t>(2, term_cols()) - 1;
        const auto rows = term_rows();
        std::vector<DockLine> lines;
#ifdef _WIN32
        if (rows >= 6 && width >= 7 && !updates.available.empty()) {
            auto tail = " to upgrade to Ember " + updates.available;
            if (tail.size() + 7 > width) tail = " to v" + updates.available;
            if (tail.size() + 7 > width) tail.clear();
            lines.push_back({std::string(st_.accent_bold()) + "/update" + st_.dim() + tail + st_.reset(),
                             7 + tail.size()});
        }
#endif
        if (rows >= 3) lines.push_back(session_line(width));

        // Only the display wraps. Explicit newlines stay in the submitted buffer.
        const auto margin = message_margin(width + 1);
        const auto room = margin ? width + 1 - 2 * margin : width;
        layout_input(buf, cursor, room);
        const auto reserved = lines.size() + 2;
        const auto height = std::min(input_rows_.size(), rows > reserved ? rows - reserved : std::size_t{1});
        const auto top = std::min(input_rows_.size() - height, input_row_ > height / 2 ? input_row_ - height / 2 : 0);
        const auto prompt_row = lines.size() + input_row_ - top;
        const auto start = input_rows_[input_row_].start;
        const auto cursor_x = margin + display_cols(buf.substr(start, cursor - start));
        for (auto i = top; i < top + height; ++i) {
            const auto& row = input_rows_[i];
            const auto prefix = margin && i == 0 ? std::string(prompt_prefix) : std::string(margin, ' ');
            const auto visible = buf.empty() ? elide(show_placeholder ? "Ask a question…" : "Message…", room)
                                             : std::string(buf.substr(row.start, row.length));
            lines.push_back({std::string(st_.accent_bold()) + prefix + st_.reset() +
                             (buf.empty() ? st_.dim() : "") + visible + st_.reset(),
                             margin + display_cols(visible)});
        }
        const auto available = rows > lines.size() + 2 ? rows - lines.size() - 2 : 0;
        std::string hint = width >= 57 ? "  / commands   ? shortcuts" : "/ cmds  ? keys";
        if (!buf.empty() && width >= 60) hint = "  Enter send   Alt+Enter new line";
        if ((shortcuts_open || !sugs.empty()) && available >= 2) {
            const bool keys = shortcuts_open && !shortcuts_tab;
            const auto count = shortcuts_open ? (keys ? kKeys.size() : kSlashCommands.size()) : sugs.size();
            const auto selected = shortcuts_open ? help_index : selected_idx;
            const auto page = std::min({count, available - 1, std::size_t(shortcuts_open ? 9 : 5)});
            const auto first = std::min(count - page, selected > page / 2 ? selected - page / 2 : 0);
            auto heading = std::string(keys ? "  Shortcuts" : "  Commands") + "   " +
                           std::to_string(selected + 1) + "/" + std::to_string(count);
            if (shortcuts_open && width >= 44) heading += keys ? "    Tab → commands" : "    Tab → shortcuts";
            heading = elide(heading, width);
            lines.push_back({std::string(st_.dim()) + heading + st_.reset(), display_cols(heading)});
            for (auto i = first; i < first + page; ++i) {
                std::string_view key, desc;
                if (keys) {
                    key = kKeys[i].first;
                    desc = kKeys[i].second;
                } else if (shortcuts_open) {
                    key = kSlashCommands[i].name;
                    desc = kSlashCommands[i].description;
                } else {
                    key = sugs[i].label;
                    desc = sugs[i].description;
                }
                const bool focus = i == selected;
                auto label = elide(std::string(focus ? "  › " : "    ") + std::string(key), width);
                std::string detail;
                const auto col = std::max<std::size_t>(18, display_cols(label) + 2);
                if (width > col + 4) detail = std::string(col - display_cols(label), ' ') + elide(desc, width - col);
                auto row = std::string(focus ? st_.accent_bold() : st_.cyan()) + label + st_.reset() +
                           (focus ? "" : st_.dim()) + detail + st_.reset();
                lines.push_back({std::move(row), display_cols(label) + display_cols(detail)});
            }
            hint = shortcuts_open ? (keys ? "  ↑↓ browse   Tab switch   Esc close" : "  ↑↓ browse   Enter insert   Esc close")
                                  : "  ↑↓ select   Tab fill   Esc dismiss";
        }
        if (rows >= 2) lines.push_back(footer(width, hint));
        std::string frame = "\x1b[?2026h\x1b[?25l" + erase_seq;
        temp_line_cols_.clear();
        temp_line_cols_.reserve(lines.size());
        for (std::size_t i = 0; i < lines.size(); ++i) {
            frame += lines[i].text;
            temp_line_cols_.push_back(lines[i].cols);
            if (i + 1 < lines.size()) frame += "\n";
        }
        const std::size_t last_row = lines.size() - 1;
        const std::size_t up_rows = last_row - prompt_row;
        frame += "\r";
        if (up_rows > 0) frame += "\x1b[" + std::to_string(up_rows) + "A";
        if (cursor_x > 0) frame += "\x1b[" + std::to_string(cursor_x) + "C";
        frame += "\x1b[?25h\x1b[?2026l";

        append_stdout(frame);
        std::cout.flush();
        temp_cursor_line_ = prompt_row;
        temp_cursor_col_ = cursor_x;
        temp_active_ = true;
    }

    const TerminalStyle& st_;
    ChatCliConfig& cfg_;
    const std::vector<ChatSession>& sessions_;
    const std::size_t& active_idx_;
    const DecoderEngine& decoder_;
    bool chatml_ = false;
    std::vector<std::string> input_history_;
    std::vector<std::size_t> temp_line_cols_;
    std::string spinner_label_ = "Generating...";
    std::size_t spinner_tick_ = 0;
    std::size_t temp_cursor_line_ = 0;
    std::size_t temp_cursor_col_ = 0;
    bool temp_active_ = false;
#ifdef _WIN32
    DWORD orig_in_mode_ = 0;
    bool have_orig_in_mode_ = false;
#endif
};

// Renders <think>...</think> blocks distinctly from the final response as tokens arrive.
class ThinkStreamRenderer {
public:
    ThinkStreamRenderer(const TerminalStyle& style, ChatTerminal& tui, bool show_thinking)
        : style_(style), tui_(tui), answer_(style), show_thinking_(show_thinking) {}

    bool answer_started() const noexcept { return answer_started_; }

    void tick_spinner() {
        if (!answer_started_ && tui_.interactive()) {
            tui_.render_think_temp(think_text_, true, "Generating...");
        }
    }

    void set_show_thinking(bool show) {
        if (show == show_thinking_) return;
        show_thinking_ = show;
        if (answer_started_) return;
        if (tui_.interactive()) {
            tui_.render_think_temp(think_text_, false, "Generating...");
            return;
        }
        if (!in_think_) return;
        if (show_thinking_ && think_text_.size() > think_printed_bytes_) {
            if (!think_banner_printed_) {
                std::cout << style_.dim() << "  [thinking]" << style_.reset() << '\n' << style_.dim();
                think_banner_printed_ = true;
                printed_any_ = true;
            } else {
                std::cout << style_.dim();
            }
            emit_text(std::string_view(think_text_).substr(think_printed_bytes_));
            think_printed_bytes_ = think_text_.size();
        } else if (!show_thinking_ && think_banner_printed_ && !think_closed_for_spinner_) {
            std::cout << style_.reset() << '\n';
            std::cout.flush();
            think_closed_for_spinner_ = true;
        }
    }

    void push(std::string_view utf8) {
        raw_.append(utf8);
        hold_.append(utf8);
        rendered_in_drain_ = false;
        drain(false);
        if (!answer_started_ && !rendered_in_drain_ && tui_.interactive()) {
            tui_.render_think_temp(think_text_, true, "Generating...");
        }
    }

    void finish() {
        finalizing_ = true;
        drain(true);
        if (tui_.interactive()) {
            if (answer_started_) emit_text({});
            if (!answer_started_) {
                tui_.clear_generating_banner();
                if (show_thinking_ && !think_text_.empty()) {
                    emit_permanent_thinking_block();
                    printed_any_ = true;
                }
            }
            tui_.finish_assistant_turn(printed_any_);
        } else if (printed_any_) {
            std::cout << style_.reset() << '\n' << std::flush;
        }
    }

    const std::string& raw_text() const noexcept { return raw_; }

private:
    void emit_text(std::string_view text) {
        if (!tui_.interactive()) {
            std::cout << terminal_text(text, true) << std::flush;
            return;
        }
        const auto cols = tui_.term_cols();
        std::string committed;
        while (!text.empty()) {
            const auto end = text.find('\n');
            pending_.append(text.substr(0, end));
            if (end == text.npos) break;
            if (auto row = answer_.line(pending_, cols)) committed += *row + "\n";
            pending_.clear();
            text.remove_prefix(end + 1);
        }
        std::string preview;
        if (!pending_.empty()) {
            auto draft = answer_;
            if (auto row = draft.line(pending_, cols, !finalizing_))
                (finalizing_ ? committed : preview) += *row;
            if (finalizing_) pending_.clear();
        }
        tui_.render_reply(committed, preview);
    }

    void emit_permanent_thinking_block() {
        std::string_view body(think_text_);
        while (!body.empty() && (body.back() == '\n' || body.back() == '\r')) {
            body.remove_suffix(1);
        }
        if (body.empty()) return;
        std::cout << style_.dim() << "  [thinking]\n\n";
        std::cout << format_reply(body, tui_.term_cols(), TerminalStyle{});
        std::cout << style_.reset() << "\n\n";
        std::cout.flush();
    }

    void print_segment(std::string_view text) {
        if (text.empty()) return;
        if (in_think_) {
            if (!think_has_non_ws_) {
                while (!text.empty() &&
                       (text.front() == '\n' || text.front() == '\r' ||
                        text.front() == ' ' || text.front() == '\t')) {
                    text.remove_prefix(1);
                }
                if (text.empty()) {
                    if (tui_.interactive() && !finalizing_) {
                        tui_.render_think_temp(think_text_, true, "Generating...");
                        rendered_in_drain_ = true;
                    }
                    return;
                }
                think_has_non_ws_ = true;
            }
            think_text_.append(text);
            if (tui_.interactive()) {
                if (!finalizing_) {
                    tui_.render_think_temp(think_text_, true, "Generating...");
                    rendered_in_drain_ = true;
                }
                return;
            }
            if (!show_thinking_) return;
            if (!think_banner_printed_ || think_closed_for_spinner_) {
                if (!think_banner_printed_) {
                    std::cout << style_.dim() << "  [thinking]" << style_.reset() << '\n' << style_.dim();
                    think_banner_printed_ = true;
                } else {
                    std::cout << style_.dim();
                }
                std::cout.flush();
                think_closed_for_spinner_ = false;
                printed_any_ = true;
            }
            emit_text(std::string_view(think_text_).substr(think_printed_bytes_));
            think_printed_bytes_ = think_text_.size();
            return;
        }
        if (!answer_started_) {
            while (!text.empty() && (text.front() == '\n' || text.front() == '\r'))
                text.remove_prefix(1);
            if (text.empty()) return;
            if (tui_.interactive()) {
                tui_.clear_generating_banner();
                if (show_thinking_ && !think_text_.empty()) {
                    emit_permanent_thinking_block();
                }
            } else if (think_banner_printed_ && !think_closed_for_spinner_) {
                std::cout << style_.reset() << '\n';
            }
            std::cout << (tui_.interactive() ? style_.bright() : style_.reset());
            if (tui_.interactive()) std::cout << style_.accent_bold() << "  ◆ Ember\n" << style_.reset();
            answer_started_ = true;
            printed_any_ = true;
        }
        emit_text(text);
    }

    void drain(bool final_flush) {
        while (!hold_.empty()) {
            const std::string_view tag = in_think_ ? "</think>" : "<think>";
            const auto pos = hold_.find(tag);
            if (pos != std::string::npos) {
                print_segment(std::string_view(hold_).substr(0, pos));
                hold_.erase(0, pos + tag.size());
                in_think_ = !in_think_;
                continue;
            }
            // Keep only a possible partial tag. Holding a fixed byte count can split UTF-8.
            auto keep = final_flush ? std::size_t{0} : std::min(hold_.size(), tag.size() - 1);
            while (keep && !hold_.ends_with(tag.substr(0, keep))) --keep;
            const std::size_t safe = hold_.size() - keep;
            if (safe == 0) break;
            print_segment(std::string_view(hold_).substr(0, safe));
            hold_.erase(0, safe);
            break;
        }
    }

    const TerminalStyle& style_;
    ChatTerminal& tui_;
    ReplyMarkdown answer_;
    std::string pending_;
    bool show_thinking_;
    bool in_think_ = false;
    bool think_has_non_ws_ = false;
    bool think_banner_printed_ = false;
    bool think_closed_for_spinner_ = false;
    bool answer_started_ = false;
    bool printed_any_ = false;
    bool rendered_in_drain_ = false;
    bool finalizing_ = false;
    std::size_t think_printed_bytes_ = 0;
    std::string think_text_;
    std::string raw_;
    std::string hold_;
};

std::string build_help_text(const TerminalStyle& st) {
    std::ostringstream out;
    out << st.accent_bold() << "\n  Commands" << st.reset() << '\n';
    for (const auto& command : kSlashCommands) {
        auto name = std::string(command.name);
        if (!command.alias.empty()) name += " " + std::string(command.alias);
        out << st.cyan() << "  " << std::left << std::setw(19) << name << st.reset() << command.description << '\n';
    }
    if (st.interactive_tui) {
        out << st.accent_bold() << "\n  Keyboard" << st.reset() << '\n';
        for (auto [key, desc] : kKeys)
            out << st.cyan() << "  " << std::setw(19) << key << st.reset() << desc << '\n';
    }
    return out.str() + "\n";
}

bool replay_session(DecoderEngine& dec, const Qwen35Tokenizer& tok, const ChatTokenIds& ids,
                    const ChatSession& s, std::size_t chunk_size, const std::atomic_bool& cancel) {
    dec.reset();
    const auto hist = build_history_tokens(tok, ids, s, false);
    if (hist.empty()) return true;
    if (hist.size() >= dec.capacity()) return false;
    const auto logits = dec.prefill(hist, chunk_size, &cancel);
    return !logits.empty();
}

} // namespace

void run_chat_cli(const ChatCliConfig& initial_cfg, std::atomic_bool& cancel_requested) {
    using Clock = std::chrono::steady_clock;
    TerminalStyle st;
    st.init();

    ChatCliConfig cfg = initial_cfg;
    if (cfg.sessions_dir.empty()) cfg.sessions_dir = default_sessions_dir();
    if (st.interactive_tui)
        std::cout << st.accent_bold() << "  Ember" << st.reset() << "  Loading model…\n" << std::flush;
    const auto setup_start = Clock::now();
    Qwen35Tokenizer tokenizer(cfg.model_path);
    Qwen35Decoder::GateUpCachePolicy cache_policy = cfg.gate_up_cache_forced;
    if (cfg.gate_up_cache_auto && cfg.available_cache_bytes)
        cache_policy = Qwen35Decoder::GateUpCacheBudget{*cfg.available_cache_bytes};

    DecoderEngineOptions eng_opts;
    eng_opts.cache_prefill_ffn_down = cfg.cache_prefill_ffn_down;
    eng_opts.cache_deltanet_f32 = cfg.cache_deltanet_f32;
    eng_opts.cache_deltanet_alpha_beta = cfg.cache_deltanet_alpha_beta;
    eng_opts.cache_deltanet_quantized = cfg.cache_deltanet_quantized;
    eng_opts.gate_up_cache = cache_policy;
    eng_opts.repacked_path = cfg.repacked_path;
    auto decoder_ptr = DecoderEngine::open(cfg.model_path, cfg.capacity, cfg.kernels, eng_opts);
    DecoderEngine& decoder = *decoder_ptr;
    const auto setup_end = Clock::now();
    const double setup_ms = std::chrono::duration<double, std::milli>(setup_end - setup_start).count();

    ChatTokenIds ids;
    if (!cfg.raw_mode) {
        ids.im_start = tokenizer.find_token("<|im_start|>");
        ids.im_end = tokenizer.find_token("<|im_end|>");
    }

    std::vector<ChatSession> sessions = load_all_sessions(cfg.sessions_dir);
    std::size_t next_id = 1;
    for (const auto& s : sessions) next_id = std::max(next_id, s.id + 1);

    std::size_t active_idx = 0;
    bool loaded_existing = false;
    bool history_loaded = true;
    std::string startup_note;
    if (cfg.initial_session_id) {
        for (std::size_t i = 0; i < sessions.size(); ++i) {
            if (sessions[i].id == *cfg.initial_session_id) {
                active_idx = i;
                loaded_existing = true;
                break;
            }
        }
        if (!loaded_existing) {
            startup_note += std::string(st.yellow()) + "Session #" + std::to_string(*cfg.initial_session_id) +
                            " not found; created new session.\n" + st.reset();
        }
    }
    if (!loaded_existing) {
        ChatSession fresh;
        fresh.id = next_id++;
        fresh.created_at = now_timestamp();
        fresh.updated_at = fresh.created_at;
        sessions.push_back(std::move(fresh));
        active_idx = sessions.size() - 1;
        if (!write_session_file(cfg.sessions_dir, sessions[active_idx]))
            throw std::runtime_error("Cannot create a session in " + cfg.sessions_dir.string());
    } else if (!sessions[active_idx].messages.empty() || !sessions[active_idx].summary.empty() ||
               !sessions[active_idx].system_prompt.empty()) {
        if (!st.interactive_tui) {
            std::cerr << st.dim() << "Restoring session #" << sessions[active_idx].id << "..." << st.reset() << '\n';
        }
        if (!replay_session(decoder, tokenizer, ids, sessions[active_idx], cfg.chunk_size, cancel_requested)) {
            startup_note += std::string(st.yellow()) + "Saved session exceeds context capacity; use /compact or /clear.\n" + st.reset();
            history_loaded = false;
            decoder.reset();
        } else if (st.interactive_tui) {
            startup_note += std::string(st.dim()) + "Restored session #" + std::to_string(sessions[active_idx].id) +
                            " (ctx " + std::to_string(decoder.committed_length()) + "/" + std::to_string(cfg.capacity) + ")\n" + st.reset();
        }
    }

    auto active = [&]() -> ChatSession& { return sessions[active_idx]; };
    ChatTerminal tui(st, cfg, sessions, active_idx, decoder, ids.chatml());
    tui.clear_and_print_banner(setup_ms, ids.chatml());
    if (!startup_note.empty()) tui.print_permanent(startup_note);

    bool need_close_turn = false;
    auto restore_history = [&] {
        cancel_requested = false;
        need_close_turn = false;
        history_loaded = replay_session(decoder, tokenizer, ids, active(), cfg.chunk_size, cancel_requested);
        if (!history_loaded) decoder.reset();
    };
    auto save_active = [&] {
        if (write_session_file(cfg.sessions_dir, active())) return true;
        tui.print_permanent(std::string(st.red()) + "Session not saved. Check write access to " +
                            cfg.sessions_dir.string() + ".\n" + st.reset());
        return false;
    };
    bool first_prompt = true;
    bool shortcuts_open = false;
    std::string line;

    for (;;) {
        const auto act = tui.read_command_or_prompt(line, decoder, first_prompt, shortcuts_open);
        if (act == ChatTerminal::ReadAction::eof) break;
        if (act == ChatTerminal::ReadAction::exit_cli) {
            save_active();
            break;
        }
        if (act == ChatTerminal::ReadAction::cycle_placement) continue;

        const std::string trimmed = trim_copy(terminal_text(line, true));
        if (trimmed.empty()) continue;
        first_prompt = false;

        if (trimmed.front() == '/' && trimmed.find('\n') == std::string::npos) {
            const auto sp = trimmed.find(' ');
            const std::string cmd = to_lower_ascii(sp == std::string::npos ? trimmed : trimmed.substr(0, sp));
            const std::string arg = sp == std::string::npos ? std::string{} : trim_copy(trimmed.substr(sp + 1));

            if (cmd == "/exit" || cmd == "/quit") {
                save_active();
                break;
            }
            if (cmd == "/update") {
#ifdef _WIN32
                if (!arg.empty()) {
                    tui.print_permanent("Usage: /update\n");
                } else if (!tui.interactive() || !tui.updates.installed()) {
                    tui.print_permanent("Use /update in an interactive chat with the installed Windows CLI.\n");
                } else if (save_active()) {
                    tui.print_permanent("Checking for updates to Ember " + std::string(ember_version) + "...\n");
                    const auto result = tui.updates.install();
                    if (result == 11) {
                        tui.print_permanent("Chat saved. Closing Ember to finish installation in the updater window.\n");
                        break;
                    }
                    tui.print_permanent(result == 0 ? "Ember is up to date.\n" :
                        "Update failed. Your current installation is unchanged. Try /update again later.\n");
                }
#else
                tui.print_permanent("Updates are available for the Windows installation only.\n");
#endif
                continue;
            }
            if (cmd == "/help") {
                tui.print_permanent(build_help_text(st));
                continue;
            }
            if (cmd == "/new") {
                if (!save_active()) continue;
                ChatSession s;
                s.id = next_id++;
                s.title = arg.empty() ? "New Chat" : arg;
                s.created_at = now_timestamp();
                s.updated_at = s.created_at;
                sessions.push_back(std::move(s));
                active_idx = sessions.size() - 1;
                decoder.reset();
                need_close_turn = false;
                history_loaded = true;
                save_active();
                tui.print_permanent(std::string(st.green()) + "Switched to new session #" + std::to_string(active().id) +
                                    " \"" + active().title + "\"\n" + st.reset());
                continue;
            }
            if (cmd == "/chats" || cmd == "/sessions") {
                std::ostringstream out;
                out << st.accent_bold() << "\n  Saved chats  " << sessions.size() << "\n" << st.reset();
                for (std::size_t i = 0; i < sessions.size(); ++i) {
                    const auto& s = sessions[i];
                    const bool is_cur = (i == active_idx);
                    const auto turns = s.messages.size() / 2;
                    const auto meta = std::to_string(turns) + (turns == 1 ? " turn" : " turns") +
                                      (s.summary.empty() ? "" : " · compacted") + "  ·  " + terminal_text(s.updated_at);
                    const auto width = tui.interactive() ? tui.term_cols() : 100;
                    const auto name = std::string(is_cur ? "  > #" : "    #") + std::to_string(s.id) + "  " + s.title;
                    const auto pad = width > meta.size() + 24 ? width - display_cols(meta) - 2 : width - 1;
                    auto label = elide(name, pad);
                    out << (is_cur ? st.accent_bold() : st.cyan()) << label << st.reset();
                    if (width > meta.size() + 24)
                        out << std::string(pad - display_cols(label) + 1, ' ') << st.dim() << meta << st.reset();
                    out << '\n';
                }
                tui.print_permanent(out.str());
                continue;
            }
            if (cmd == "/switch" || cmd == "/resume") {
                if (arg.empty()) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /switch <id|title>\n" + st.reset());
                    continue;
                }
                std::optional<std::size_t> target;
                std::size_t parsed_id = 0;
                const auto [pend, pec] = std::from_chars(arg.data(), arg.data() + arg.size(), parsed_id);
                if (pec == std::errc{} && pend == arg.data() + arg.size()) {
                    for (std::size_t i = 0; i < sessions.size(); ++i)
                        if (sessions[i].id == parsed_id) { target = i; break; }
                } else {
                    for (std::size_t i = 0; i < sessions.size(); ++i)
                        if (contains_icase(sessions[i].title, arg)) { target = i; break; }
                }
                if (!target) {
                    tui.print_permanent(std::string(st.red()) + "Session not found: " + arg + st.reset() + "\n");
                    continue;
                }
                if (!save_active()) continue;
                active_idx = *target;
                const auto r0 = Clock::now();
                restore_history();
                if (!history_loaded) {
                    tui.print_permanent(std::string(st.yellow()) +
                                        "History exceeds context. Use /compact or reopen with more context.\n" + st.reset());
                } else {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                    std::ostringstream out;
                    out << st.green() << "Switched to #" << active().id << " \"" << active().title
                        << "\" (ctx " << decoder.committed_length() << "/" << cfg.capacity
                        << ", replayed in " << std::fixed << std::setprecision(0) << ms << " ms)"
                        << st.reset() << '\n';
                    tui.print_permanent(out.str());
                }
                continue;
            }
            if (cmd == "/rename") {
                if (arg.empty()) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /rename <title>\n" + st.reset());
                    continue;
                }
                active().title = arg;
                active().updated_at = now_timestamp();
                save_active();
                tui.print_permanent(std::string(st.green()) + "Renamed session #" + std::to_string(active().id) +
                                    " to \"" + arg + "\"" + st.reset() + "\n");
                continue;
            }
            if (cmd == "/delete") {
                std::size_t del_id = 0;
                const auto [dend, dec] = std::from_chars(arg.data(), arg.data() + arg.size(), del_id);
                if (arg.empty() || dec != std::errc{} || dend != arg.data() + arg.size()) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /delete <id>\n" + st.reset());
                    continue;
                }
                std::optional<std::size_t> pos;
                for (std::size_t i = 0; i < sessions.size(); ++i)
                    if (sessions[i].id == del_id) { pos = i; break; }
                if (!pos) {
                    tui.print_permanent(std::string(st.red()) + "Session #" + std::to_string(del_id) + " not found\n" + st.reset());
                    continue;
                }
                if (sessions.size() == 1) {
                    tui.print_permanent(std::string(st.yellow()) + "Cannot delete the only session; use /clear instead.\n" + st.reset());
                    continue;
                }
                std::error_code fec;
                std::filesystem::remove(session_file_path(cfg.sessions_dir, del_id), fec);
                if (fec) {
                    tui.print_permanent(std::string(st.red()) + "Cannot delete session: " + fec.message() + "\n" + st.reset());
                    continue;
                }
                const bool deleted_active = (*pos == active_idx);
                sessions.erase(sessions.begin() + static_cast<std::ptrdiff_t>(*pos));
                if (deleted_active) {
                    active_idx = 0;
                    need_close_turn = false;
                    restore_history();
                } else if (*pos < active_idx) {
                    --active_idx;
                }
                tui.print_permanent(std::string(st.green()) + "Deleted session #" + std::to_string(del_id) +
                                    ". Active: #" + std::to_string(active().id) + st.reset() + "\n");
                continue;
            }
            if (cmd == "/clear" || cmd == "/reset") {
                cancel_requested = false;
                decoder.reset();
                history_loaded = true;
                active().messages.clear();
                active().summary.clear();
                active().updated_at = now_timestamp();
                need_close_turn = false;
                save_active();
                if (tui.interactive()) {
                    tui.clear_and_print_banner(0.0, ids.chatml());
                }
                tui.print_permanent(std::string(st.green()) + "Cleared session #" + std::to_string(active().id) +
                                    " (ctx 0/" + std::to_string(cfg.capacity) + ")\n" + st.reset());
                continue;
            }
            if (cmd == "/context" || cmd == "/stats") {
                const std::size_t used = decoder.committed_length();
                const double pct_d = cfg.capacity ? (used * 100.0 / cfg.capacity) : 0.0;
                std::ostringstream out;
                out << st.bold() << "Context & Runtime\n" << st.reset()
                    << "  Session:    #" << active().id << " \"" << active().title << "\"\n"
                    << "  Context:    " << format_ctx_bar(used, cfg.capacity) << ' ' << used << '/' << cfg.capacity
                    << " (" << std::fixed << std::setprecision(1) << pct_d << "%)\n"
                    << "  Messages:   " << active().messages.size()
                    << (active().summary.empty() ? "" : " (+ compacted summary)") << '\n'
                    << "  Workers:    " << decoder.kernels().workers
                    << " | placement=" << placement_label(decoder.kernels().placement)
                    << " | chunk=" << cfg.chunk_size << " | max_tokens=" << cfg.max_new_tokens << '\n'
                    << "  Thinking:   " << (cfg.show_thinking ? "on" : "off")
                    << " | timing=" << (cfg.show_timing ? "on" : "off")
                    << " | template=" << (ids.chatml() ? "chatml" : "raw") << '\n';
                tui.print_permanent(out.str());
                continue;
            }
            if (cmd == "/history") {
                std::size_t limit = active().messages.size();
                if (!arg.empty()) {
                    std::size_t n = 0;
                    const auto [hend, hec] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
                    if (hec == std::errc{} && hend == arg.data() + arg.size() && n > 0)
                        limit = std::min(limit, n);
                }
                std::ostringstream out;
                if (!active().summary.empty()) {
                    out << st.dim() << "[Summary]" << st.reset() << '\n'
                        << (tui.interactive() ? format_reply(active().summary, tui.term_cols(), st)
                                              : terminal_text(active().summary, true)) << '\n';
                }
                const std::size_t start = active().messages.size() - limit;
                for (std::size_t i = start; i < active().messages.size(); ++i) {
                    const auto& m = active().messages[i];
                    out << (m.role == "user" ? st.cyan() : st.green()) << m.role
                        << st.dim() << " (" << m.timestamp << "):" << st.reset();
                    if (tui.interactive())
                        out << '\n' << (m.role == "assistant" ? format_reply(m.content, tui.term_cols(), st)
                                                              : format_message(m.content, tui.term_cols()));
                    else out << ' ' << terminal_text(m.content, true);
                    out << '\n';
                }
                tui.print_permanent(out.str());
                continue;
            }
            if (cmd == "/export") {
                if (arg.empty()) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /export <file.md>\n" + st.reset());
                    continue;
                }
                std::ofstream out(arg, std::ios::binary | std::ios::trunc);
                if (!out) {
                    tui.print_permanent(std::string(st.red()) + "Cannot write " + arg + st.reset() + "\n");
                    continue;
                }
                out << "# " << active().title << "\n\n";
                if (!active().system_prompt.empty()) out << "**System:** " << active().system_prompt << "\n\n";
                if (!active().summary.empty()) out << "## Summary\n\n" << active().summary << "\n\n";
                for (const auto& m : active().messages)
                    out << "### " << m.role << " (" << m.timestamp << ")\n\n" << m.content << "\n\n";
                out.close();
                if (!out) {
                    tui.print_permanent(std::string(st.red()) + "Export failed: " + arg + st.reset() + "\n");
                    continue;
                }
                tui.print_permanent(std::string(st.green()) + "Exported to " + arg + st.reset() + "\n");
                continue;
            }
            if (cmd == "/placement") {
                WorkerPlacement next_p = decoder.kernels().placement;
                if (arg == "p") next_p = WorkerPlacement::p_cores;
                else if (arg == "os") next_p = WorkerPlacement::os;
                else if (arg == "e") next_p = WorkerPlacement::e_cores;
                else {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /placement <p|os|e>\n" + st.reset());
                    continue;
                }
                decoder.set_workers(decoder.kernels().workers, next_p);
                const auto* pool = decoder.thread_pool();
                std::ostringstream out;
                out << st.green() << "Placement set to " << placement_label(next_p)
                    << " (affinity=" << (pool && pool->affinity_applied() ? "applied" : "os-default")
                    << ", workers=" << decoder.kernels().workers << ")" << st.reset() << '\n';
                tui.print_permanent(out.str());
                continue;
            }
            if (cmd == "/workers") {
                std::size_t w = 0;
                const auto [wend, wec] = std::from_chars(arg.data(), arg.data() + arg.size(), w);
                if (wec != std::errc{} || wend != arg.data() + arg.size() || w == 0 || w > 16) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /workers <1..16>\n" + st.reset());
                    continue;
                }
                decoder.set_workers(w, decoder.kernels().placement);
                tui.print_permanent(std::string(st.green()) + "Workers set to " + std::to_string(w) +
                                    " (placement=" + placement_label(decoder.kernels().placement) + ")" + st.reset() + "\n");
                continue;
            }
            if (cmd == "/system") {
                if (arg.empty()) {
                    tui.print_permanent(std::string(st.dim()) + "System prompt: " +
                                        (active().system_prompt.empty() ? "(none)" : active().system_prompt) +
                                        st.reset() + "\n");
                    continue;
                }
                const auto old_prompt = active().system_prompt;
                active().system_prompt = (arg == "off") ? std::string{} : arg;
                restore_history();
                if (!history_loaded) {
                    active().system_prompt = old_prompt;
                    restore_history();
                    tui.print_permanent(std::string(st.yellow()) + "Could not fit the system prompt. Previous prompt restored.\n" + st.reset());
                } else {
                    active().updated_at = now_timestamp();
                    save_active();
                    tui.print_permanent(std::string(st.green()) + "System prompt updated (ctx " +
                                        std::to_string(decoder.committed_length()) + "/" + std::to_string(cfg.capacity) +
                                        ")" + st.reset() + "\n");
                }
                continue;
            }
            if (cmd == "/think") {
                if (arg.empty()) cfg.show_thinking = !cfg.show_thinking;
                else if (arg == "on") cfg.show_thinking = true;
                else if (arg == "off") cfg.show_thinking = false;
                else { tui.print_permanent(std::string(st.yellow()) + "Usage: /think [on|off]\n" + st.reset()); continue; }
                tui.print_permanent(std::string(st.green()) + "Show thinking: " +
                                    (cfg.show_thinking ? "on" : "off") + st.reset() + "\n");
                continue;
            }
            if (cmd == "/timing") {
                if (arg == "on") cfg.show_timing = true;
                else if (arg == "off") cfg.show_timing = false;
                else { tui.print_permanent(std::string(st.yellow()) + "Usage: /timing <on|off>\n" + st.reset()); continue; }
                tui.print_permanent(std::string(st.green()) + "Timing footer: " +
                                    (cfg.show_timing ? "on" : "off") + st.reset() + "\n");
                continue;
            }
            if (cmd == "/max-tokens") {
                std::size_t m = 0;
                const auto [mend, mec] = std::from_chars(arg.data(), arg.data() + arg.size(), m);
                if (mec != std::errc{} || mend != arg.data() + arg.size() || m == 0) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /max-tokens <N>\n" + st.reset());
                    continue;
                }
                cfg.max_new_tokens = m;
                tui.print_permanent(std::string(st.green()) + "Max new tokens set to " +
                                    std::to_string(m) + st.reset() + "\n");
                continue;
            }
            if (cmd == "/chunk") {
                std::size_t c = 0;
                const auto [cend, cec] = std::from_chars(arg.data(), arg.data() + arg.size(), c);
                if (cec != std::errc{} || cend != arg.data() + arg.size() || c == 0 || c > Qwen35Decoder::max_chunk) {
                    tui.print_permanent(std::string(st.yellow()) + "Usage: /chunk <1..64>\n" + st.reset());
                    continue;
                }
                cfg.chunk_size = c;
                tui.print_permanent(std::string(st.green()) + "Chunk size set to " +
                                    std::to_string(c) + st.reset() + "\n");
                continue;
            }
            if (cmd == "/compact") {
                auto& s = active();
                if (s.messages.empty() && s.summary.empty()) {
                    tui.print_permanent(std::string(st.yellow()) + "Nothing to compact yet.\n" + st.reset());
                    continue;
                }
                const std::size_t before_tokens = decoder.committed_length();
                const std::size_t keep_recent = s.messages.size() > 2 ? 2 : 0;
                const std::size_t compact_end = s.messages.size() - keep_recent;

                std::string transcript;
                if (!s.summary.empty()) transcript += "Previous summary:\n" + s.summary + "\n\n";
                const std::size_t end_idx = compact_end > 0 ? compact_end : s.messages.size();
                for (std::size_t i = 0; i < end_idx; ++i)
                    transcript += s.messages[i].role + ": " + s.messages[i].content + "\n";

                std::string compact_prompt =
                    "Summarize the conversation below concisely for continuing work. "
                    "Preserve key facts, user goals, decisions, file paths, commands, and numbers. "
                    "Output bullet points only.\n";
                if (!arg.empty()) compact_prompt += "Focus specifically on: " + arg + "\n";
                compact_prompt += "\n" + transcript;

                std::vector<std::uint32_t> ctokens;
                if (ids.chatml()) {
                    append_chatml_block(tokenizer, ids, "user", compact_prompt, ctokens, true);
                    append_chatml_block(tokenizer, ids, "assistant", "<think>\n</think>\n", ctokens, false);
                } else {
                    append_encoded(tokenizer, compact_prompt + "\nSummary:\n", ctokens);
                }
                if (ctokens.size() >= cfg.capacity) {
                    tui.print_permanent(std::string(st.yellow()) +
                        "Summary prompt does not fit. Reopen with a larger context to compact this chat.\n" + st.reset());
                    continue;
                }

                tui.print_permanent(std::string(st.dim()) + "Compacting " + std::to_string(before_tokens) +
                                    " tokens...\n" + st.reset());
                cancel_requested = false;
                decoder.reset();
                auto logits = decoder.prefill(ctokens, cfg.chunk_size, &cancel_requested);
                if (logits.empty()) {
                    tui.print_permanent(std::string(st.yellow()) + "Compaction cancelled; restoring session.\n" + st.reset());
                    restore_history();
                    continue;
                }
                std::string raw_summary;
                ChatUtf8Buffer u8;
                std::uint32_t last_id = 0;
                const std::size_t summary_cap = std::min<std::size_t>(192, cfg.capacity - decoder.committed_length());
                bool summary_complete = false;
                for (std::size_t i = 0; i < summary_cap; ++i) {
                    if (tui.poll_cancel_input(cancel_requested)) break;
                    if (i != 0) {
                        if (decoder.committed_length() >= cfg.capacity) break;
                        logits = decoder.step(last_id);
                        if (tui.poll_cancel_input(cancel_requested)) break;
                    }
                    const auto choice = choose_greedy_token(logits, tokenizer);
                    if (choice.ends_generation) { summary_complete = true; break; }
                    last_id = choice.token_id;
                    const std::array tok_arr{last_id};
                    u8.feed(tokenizer.decode(tok_arr, false), raw_summary);
                }
                u8.flush(raw_summary);
                std::string compacted = strip_thinking_text(raw_summary);
                if (cancel_requested || compacted.empty() || !summary_complete) {
                    restore_history();
                    tui.print_permanent(std::string(st.yellow()) +
                        "Compaction stopped without a complete summary. History preserved.\n" + st.reset());
                    continue;
                }
                ChatSession candidate = s;
                candidate.summary = std::move(compacted);
                candidate.messages.erase(candidate.messages.begin(),
                    candidate.messages.begin() + static_cast<std::ptrdiff_t>(end_idx));
                candidate.updated_at = now_timestamp();
                if (!replay_session(decoder, tokenizer, ids, candidate, cfg.chunk_size, cancel_requested) ||
                    !write_session_file(cfg.sessions_dir, candidate)) {
                    restore_history();
                    tui.print_permanent(std::string(st.red()) +
                        "Could not load or save the summary. History preserved.\n" + st.reset());
                    continue;
                }
                s = std::move(candidate);
                history_loaded = true;
                need_close_turn = false;
                const std::size_t after_tokens = decoder.committed_length();
                const std::size_t saved = before_tokens > after_tokens ? before_tokens - after_tokens : 0;
                const double pct_saved = before_tokens > 0 ? (saved * 100.0 / before_tokens) : 0.0;
                std::ostringstream out;
                out << st.green() << "Compacted session #" << s.id << ": "
                    << before_tokens << " -> " << after_tokens << " tokens"
                    << " (saved " << saved << ", " << std::fixed << std::setprecision(1) << pct_saved << "%)"
                    << st.reset() << '\n';
                tui.print_permanent(out.str());
                continue;
            }
            tui.print_permanent(std::string(st.red()) + "Unknown command: " + cmd + " (type / or /help)\n" + st.reset());
            continue;
        }

        // Normal user message turn.
        auto& s = active();
        if (!history_loaded) {
            tui.print_permanent(std::string(st.yellow()) +
                "History does not fit. Use /compact, /new or reopen with more context.\n" + st.reset());
            continue;
        }
        std::string sys_combined = s.system_prompt;
        if (!s.summary.empty()) {
            if (!sys_combined.empty()) sys_combined += "\n\n";
            sys_combined += "Conversation summary from earlier turns:\n" + s.summary;
        }
        const auto turn_tokens = build_turn_delta_tokens(
            tokenizer, ids, decoder.committed_length(), need_close_turn, sys_combined, trimmed);
        if (turn_tokens.empty()) continue;
        if (turn_tokens.size() >= cfg.capacity - decoder.committed_length()) {
            tui.print_permanent(std::string(st.yellow()) + "Context nearly full (" +
                                std::to_string(decoder.committed_length()) + "/" + std::to_string(cfg.capacity) +
                                "). Run /compact or /new before sending another message.\n" + st.reset());
            continue;
        }

        tui.begin_user_turn(trimmed);
        cancel_requested = false;
        const auto prefill_start = Clock::now();
        auto logits = decoder.prefill(turn_tokens, cfg.chunk_size, &cancel_requested);
        const auto prefill_end = Clock::now();
        if (logits.empty()) {
            tui.finish_assistant_turn(false);
            restore_history();
            tui.print_permanent(std::string(st.yellow()) + "Turn cancelled during prompt evaluation.\n" + st.reset());
            continue;
        }

        Clock::time_point first_token{};
        std::size_t gen_count = 0;
        std::size_t decode_steps = 0;
        std::chrono::nanoseconds decode_time{};
        std::uint32_t last_id = 0;
        bool ended_cleanly = false;
        std::string stop = "output limit";

        ChatUtf8Buffer u8;
        ThinkStreamRenderer renderer(st, tui, cfg.show_thinking);
        const std::size_t gen_budget = std::min(cfg.max_new_tokens, cfg.capacity - decoder.committed_length());
        for (std::size_t i = 0; i < gen_budget; ++i) {
            bool toggled = false;
            if (tui.poll_cancel_input(cancel_requested, &toggled)) { stop = "cancelled"; break; }
            if (toggled) renderer.set_show_thinking(cfg.show_thinking);
            if (i != 0) {
                if (decoder.committed_length() >= cfg.capacity) { stop = "context limit"; break; }
                const auto step_start = Clock::now();
                logits = decoder.step(last_id);
                decode_time += Clock::now() - step_start;
                ++decode_steps;
                toggled = false;
                if (tui.poll_cancel_input(cancel_requested, &toggled)) { stop = "cancelled"; break; }
                if (toggled) renderer.set_show_thinking(cfg.show_thinking);
            }
            const auto choice = choose_greedy_token(logits, tokenizer);
            if (choice.ends_generation) {
                stop = "end-of-turn";
                ended_cleanly = true;
                break;
            }
            last_id = choice.token_id;
            if (gen_count == 0) first_token = Clock::now();
            ++gen_count;
            std::string chunk_utf8;
            const std::array tok_arr{last_id};
            u8.feed(tokenizer.decode(tok_arr, false), chunk_utf8);
            if (!chunk_utf8.empty()) {
                renderer.push(chunk_utf8);
            } else {
                renderer.tick_spinner();
            }
            if (cfg.trace_tokens) {
                tui.print_permanent("generated token " + std::to_string(gen_count) + ": " + std::to_string(last_id) + "\n");
            }
        }
        std::string tail_utf8;
        u8.flush(tail_utf8);
        if (!tail_utf8.empty()) renderer.push(tail_utf8);
        renderer.finish();
        // Greedy sampling selects the last token before it is evaluated. Commit it
        // so that the next turn sees the same suffix that was streamed.
        if (stop == "cancelled") {
            restore_history();
            tui.print_permanent(std::string(st.yellow()) + "Stopped. Turn discarded.\n" + st.reset());
            continue;
        }
        if (gen_count && !ended_cleanly && decoder.committed_length() < cfg.capacity) {
            const auto step_start = Clock::now();
            decoder.step(last_id);
            decode_time += Clock::now() - step_start;
            ++decode_steps;
            if (decoder.committed_length() == cfg.capacity) stop = "context limit";
        }
        need_close_turn = true;

        const std::string reply_clean = strip_thinking_text(renderer.raw_text());
        if (reply_clean.empty()) {
            const auto* reason = ended_cleanly ? "The model returned an empty reply." :
                stop == "context limit" ? "Context full before the answer. Use /compact or /new." :
                "No answer before the token limit. Increase /max-tokens and retry.";
            tui.print_permanent(std::string(st.yellow()) + reason + st.reset() + "\n");
        }
        const std::string ts = now_timestamp();
        if (s.messages.empty() && s.title == "New Chat") s.title = make_auto_title(trimmed);
        s.messages.push_back({"user", trimmed, ts});
        s.messages.push_back({"assistant", reply_clean, ts});
        s.updated_at = ts;
        save_active();

        if (cfg.show_timing) {
            const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
            const double p_ms = ms(prefill_end - prefill_start);
            const double d_ms = ms(decode_time);
            const double p_tps = p_ms > 0.0 ? turn_tokens.size() * 1000.0 / p_ms : 0.0;
            const double d_tps = d_ms > 0.0 ? decode_steps * 1000.0 / d_ms : 0.0;
            std::ostringstream out;
            out << "  " << std::fixed << std::setprecision(1) << "prefill " << p_tps
                << " tok/s  ·  decode " << d_tps << " tok/s";
            if (gen_count) out << "  ·  first " << std::setprecision(0) << ms(first_token - prefill_start) << " ms";
            out << "  ·  " << gen_count << (gen_count == 1 ? " token" : " tokens");
            if (!ended_cleanly) out << "  ·  " << stop;
            if (tui.interactive() && display_cols(out.str()) >= tui.term_cols()) {
                out.str("");
                out << "  " << gen_count << " tok  ·  " << std::setprecision(1) << d_tps << " tok/s";
                if (!ended_cleanly) out << "  ·  " << stop;
            }
            tui.print_permanent(std::string(st.dim()) + out.str() + st.reset() + "\n\n");
        }
    }
}

} // namespace pocketforge
