#pragma once

#include "json-schema.h"
#include "json.h"
#include "llama.h"
#include "trie.h"

#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <string>
#include <string_view>
#include <functional>
#include <vector>
#include <variant>

struct common_grammar_builder;

class common_peg_parser_builder;

using common_peg_parser_id = size_t;
constexpr common_peg_parser_id COMMON_PEG_INVALID_PARSER_ID = static_cast<common_peg_parser_id>(-1);

using common_peg_ast_id = size_t;
constexpr common_peg_ast_id COMMON_PEG_INVALID_AST_ID = static_cast<common_peg_ast_id>(-1);

// Lightweight wrapper around common_peg_parser_id for convenience
class common_peg_parser {
    common_peg_parser_id id_;
    common_peg_parser_builder & builder_;

  public:
    common_peg_parser(const common_peg_parser & other) : id_(other.id_), builder_(other.builder_) {}
    common_peg_parser(common_peg_parser_id id, common_peg_parser_builder & builder) : id_(id), builder_(builder) {}

    common_peg_parser & operator=(const common_peg_parser & other);
    common_peg_parser & operator+=(const common_peg_parser & other);
    common_peg_parser & operator|=(const common_peg_parser & other);

    operator common_peg_parser_id() const { return id_; }
    common_peg_parser_id id() const { return id_; }

    common_peg_parser_builder & builder() const { return builder_; }

    // Creates a sequence
    common_peg_parser operator+(const common_peg_parser & other) const;

    // Creates a sequence separated by spaces.
    common_peg_parser operator<<(const common_peg_parser & other) const;

    // Creates a choice
    common_peg_parser operator|(const common_peg_parser & other) const;

    common_peg_parser operator+(const char * str) const;
    common_peg_parser operator+(const std::string & str) const;
    common_peg_parser operator<<(const char * str) const;
    common_peg_parser operator<<(const std::string & str) const;
    common_peg_parser operator|(const char * str) const;
    common_peg_parser operator|(const std::string & str) const;
};

common_peg_parser operator+(const char * str, const common_peg_parser & p);
common_peg_parser operator+(const std::string & str, const common_peg_parser & p);
common_peg_parser operator<<(const char * str, const common_peg_parser & p);
common_peg_parser operator<<(const std::string & str, const common_peg_parser & p);
common_peg_parser operator|(const char * str, const common_peg_parser & p);
common_peg_parser operator|(const std::string & str, const common_peg_parser & p);

enum common_peg_parse_result_type {
    COMMON_PEG_PARSE_RESULT_FAIL            = 0,
    COMMON_PEG_PARSE_RESULT_SUCCESS         = 1,
    COMMON_PEG_PARSE_RESULT_NEED_MORE_INPUT = 2,
};

const char * common_peg_parse_result_type_name(common_peg_parse_result_type type);

// A run of input bytes that does not decode as UTF-8
struct common_peg_invalid_utf8 {
    size_t pos;
    size_t len;
};

struct common_peg_ast_node {
    common_peg_ast_id id;
    std::string rule;
    std::string tag;
    size_t start;
    size_t end;
    std::vector<common_peg_ast_id> children;

    bool is_partial = false;

    // Invalid UTF-8 inside the node, in ascending order
    std::vector<common_peg_invalid_utf8> invalid_utf8;

    // The bytes [start, end) of the input the node was parsed from, clamped to the input
    std::string_view slice(std::string_view input) const;

    // Returns the text with every invalid run replaced by U+FFFD
    std::string sanitized_text(std::string_view input) const;
};

struct common_peg_parse_result;

using common_peg_ast_visitor = std::function<void(const common_peg_ast_node & node)>;

// Nodes only hold offsets into the input. The arena keeps a view of the input the nodes were parsed from, rebound by every parse entry point and every append to the parse context.
class common_peg_ast_arena {
    std::vector<common_peg_ast_node> nodes_;
    std::string_view                 input_view_;
  public:
    common_peg_ast_id add_node(
        const std::string & rule,
        const std::string & tag,
        size_t start,
        size_t end,
        std::vector<common_peg_ast_id> children,
        bool is_partial = false,
        std::vector<common_peg_invalid_utf8> invalid_utf8 = {}
    ) {
        common_peg_ast_id id = nodes_.size();
        nodes_.push_back({id, rule, tag, start, end, std::move(children), is_partial, std::move(invalid_utf8)});
        return id;
    }

    const common_peg_ast_node & get(common_peg_ast_id id) const { return nodes_.at(id); }

    common_peg_ast_id find_by_tag(const common_peg_ast_node & parent, const std::string & tag, int max_depth = 3) const;
    common_peg_ast_id find_by_rule(const common_peg_ast_node & parent, const std::string & tag, int max_depth = 3) const;

    size_t size() const { return nodes_.size(); }

    void clear() { nodes_.clear(); }

    // Drops every node from count on
    void truncate(size_t count) {
        if (count < nodes_.size()) {
            nodes_.resize(count);
        }
    }

    void             bind_input(std::string_view input) { input_view_ = input; }
    std::string_view input_view() const { return input_view_; }

    std::string_view text(const common_peg_ast_node & node) const { return node.slice(input_view_); }
    std::string_view text(common_peg_ast_id id) const { return text(get(id)); }

    std::string sanitized_text(const common_peg_ast_node & node) const { return node.sanitized_text(input_view_); }
    std::string sanitized_text(common_peg_ast_id id) const { return sanitized_text(get(id)); }

    void visit(common_peg_ast_id id, const common_peg_ast_visitor & visitor) const;
    void visit(const common_peg_parse_result & result, const common_peg_ast_visitor & visitor) const;

    std::string dump() const;
};

struct common_peg_parse_result {
    common_peg_parse_result_type type = COMMON_PEG_PARSE_RESULT_FAIL;
    size_t start = 0;
    size_t end = 0;

    std::vector<common_peg_ast_id> nodes;

    // Invalid UTF-8 consumed by this result, carried up to the enclosing AST nodes
    std::vector<common_peg_invalid_utf8> invalid_utf8;

    common_peg_parse_result() = default;

    common_peg_parse_result(common_peg_parse_result_type type, size_t start)
        : type(type), start(start), end(start) {}

    common_peg_parse_result(common_peg_parse_result_type type, size_t start, size_t end)
        : type(type), start(start), end(end) {}

    common_peg_parse_result(common_peg_parse_result_type type, size_t start, size_t end, std::vector<common_peg_ast_id> nodes, std::vector<common_peg_invalid_utf8> invalid_utf8 = {})
        : type(type), start(start), end(end), nodes(std::move(nodes)), invalid_utf8(std::move(invalid_utf8)) {}

    bool fail() const { return type == COMMON_PEG_PARSE_RESULT_FAIL; }
    bool need_more_input() const { return type == COMMON_PEG_PARSE_RESULT_NEED_MORE_INPUT; }
    bool success() const { return type == COMMON_PEG_PARSE_RESULT_SUCCESS; }
};

enum common_peg_parse_flags {
    COMMON_PEG_PARSE_FLAG_NONE     = 0,
    COMMON_PEG_PARSE_FLAG_LENIENT  = 1 << 0,
    COMMON_PEG_PARSE_FLAG_DEBUG    = 1 << 1,
    COMMON_PEG_PARSE_FLAG_COMPLETE = 1 << 2,
};

inline common_peg_parse_flags operator|(common_peg_parse_flags a, common_peg_parse_flags b) {
    return static_cast<common_peg_parse_flags>(int(a) | int(b));
}

inline common_peg_parse_flags & operator|=(common_peg_parse_flags & a, common_peg_parse_flags b) {
    return a = a | b;
}

inline common_peg_parse_flags operator&(common_peg_parse_flags a, common_peg_parse_flags b) {
    return static_cast<common_peg_parse_flags>(int(a) & int(b));
}

inline common_peg_parse_flags operator~(common_peg_parse_flags a) {
    return static_cast<common_peg_parse_flags>(~int(a));
}

struct common_peg_recursion_error : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct common_peg_token {
    std::string      text;
    llama_token_attr attr;
};

struct common_peg_tokens {
    std::unordered_map<llama_token, common_peg_token> tokens;
    std::unordered_map<std::string, llama_token>      ids;

    common_peg_tokens() = default;
    explicit common_peg_tokens(const llama_vocab * vocab);

    // LLAMA_TOKEN_NULL if text is not a special token
    llama_token token_id(const std::string & text) const;
};

class common_peg_arena;
struct common_peg_stream_memo;

struct common_peg_parse_context {
    std::string input;               // [h,   e,  l,  l,  o,  _,  w,  o,  r,  l,  d]
    std::vector<llama_token> tokens; // [id, -1, -1, -1, -1, id, -1, -1, -1, -1, -1]
    common_peg_parse_flags flags;
    common_peg_ast_arena ast;

    int parse_depth;
    std::vector<int> rule_depth; // index: rule child id
    int rule_level = 0;          // rule frames active, summed over all rules

    // set by common_peg_arena::parse_streaming while it runs
    common_peg_stream_memo * memo = nullptr;

    common_peg_parse_context(common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_NONE)
        : flags(flags), parse_depth(0) { ast.bind_input(input); }

    common_peg_parse_context(const std::string & input, common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_NONE)
        : input(input), flags(flags), parse_depth(0) { ast.bind_input(this->input); }

    common_peg_parse_context(std::string input, std::vector<llama_token> tokens, common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_NONE)
        : input(std::move(input)), tokens(std::move(tokens)), flags(flags), parse_depth(0) {
        GGML_ASSERT(this->tokens.empty() || this->tokens.size() == this->input.size());
        ast.bind_input(this->input);
    }

    // the arena views the input, so every copy and move rebinds it to its own input
    common_peg_parse_context(const common_peg_parse_context & other)
        : input(other.input), tokens(other.tokens), flags(other.flags), ast(other.ast),
          parse_depth(other.parse_depth), rule_depth(other.rule_depth), rule_level(other.rule_level) {
        ast.bind_input(input);
    }

    common_peg_parse_context(common_peg_parse_context && other) noexcept
        : input(std::move(other.input)), tokens(std::move(other.tokens)), flags(other.flags), ast(std::move(other.ast)),
          parse_depth(other.parse_depth), rule_depth(std::move(other.rule_depth)), rule_level(other.rule_level) {
        ast.bind_input(input);
        other.ast.bind_input(other.input);
    }

    common_peg_parse_context & operator=(const common_peg_parse_context & other) {
        if (this != &other) {
            input       = other.input;
            tokens      = other.tokens;
            flags       = other.flags;
            ast         = other.ast;
            parse_depth = other.parse_depth;
            rule_depth  = other.rule_depth;
            rule_level  = other.rule_level;
            memo        = nullptr;
            ast.bind_input(input);
        }
        return *this;
    }

    common_peg_parse_context & operator=(common_peg_parse_context && other) noexcept {
        if (this != &other) {
            input       = std::move(other.input);
            tokens      = std::move(other.tokens);
            flags       = other.flags;
            ast         = std::move(other.ast);
            parse_depth = other.parse_depth;
            rule_depth  = std::move(other.rule_depth);
            rule_level  = other.rule_level;
            memo        = nullptr;
            ast.bind_input(input);
            other.ast.bind_input(other.input);
        }
        return *this;
    }

    // Appends to the input. Tokens must cover the text byte for byte, or be empty when the context has no tokens.
    void append_input(std::string_view text, const std::vector<llama_token> & text_tokens = {});

    bool is_lenient() const { return flags & COMMON_PEG_PARSE_FLAG_LENIENT; }
    bool is_debug() const { return flags & COMMON_PEG_PARSE_FLAG_DEBUG; }
    bool is_complete() const { return flags & COMMON_PEG_PARSE_FLAG_COMPLETE; }
};

// Key of a memoized parse: a parser at a start position
struct common_peg_memo_key {
    common_peg_parser_id parser_id;
    size_t               start_pos;

    bool operator==(const common_peg_memo_key & other) const {
        return parser_id == other.parser_id && start_pos == other.start_pos;
    }
};

struct common_peg_memo_key_hash {
    size_t operator()(const common_peg_memo_key & key) const;
};

// What a streaming parse keeps from the parts of the input that more input can no longer change
struct common_peg_memo_entry {
    enum kind_type : uint8_t {
        SCAN,   // leaf scan (until, string, unbounded chars): resume at finalized_pos
        REPEAT, // repetition: the finalized iterations
        RESULT, // a rule, choice, sequence or tag whose result no longer depends on the end of the input
    };

    kind_type kind = SCAN;

    // SCAN and REPEAT
    size_t finalized_pos = 0;
    int    match_count   = 0;

    // SCAN with done set, and RESULT
    bool                        done = false;
    common_peg_parse_result_type type = COMMON_PEG_PARSE_RESULT_FAIL;
    size_t                      end  = 0;

    // REPEAT and RESULT: rule frames the parse nested, to keep the recursion limit exact on reuse
    int rule_height = 0;

    std::vector<common_peg_ast_id>       nodes;
    std::vector<common_peg_invalid_utf8> invalid_utf8;
};

// State of an incremental parse over an input that only grows, see common_peg_arena::parse_streaming.
// Results are reused only when their parse never looked at the end of the input (an EOF probe), so reusing them gives the same result and AST a parse from scratch gives.
struct common_peg_stream_memo {
    static constexpr size_t MAX_MEMO_ENTRIES     = 8192;
    static constexpr size_t MAX_PINNED_AST_NODES = 65536;
    static constexpr size_t MIN_MEMO_SPAN        = 32; // bytes a result or a scan must cover to be kept
    static constexpr int    MIN_REPEAT_DELTA     = 4;  // iterations a repetition checkpoint must gain to be rewritten

    std::unordered_map<common_peg_memo_key, common_peg_memo_entry, common_peg_memo_key_hash> entries;

    // nodes below this count are referenced by entries and survive between parses
    size_t pinned_ast_count = 0;

    // parses whose result could change when more input is appended, in the last parse
    size_t eof_probes = 0;

    // the highest rule_level reached since the innermost memoized parse started
    int level_watermark = 0;

    // the open leaf scan that ended the last parse waiting for more input
    common_peg_parser_id tail_parser_id     = COMMON_PEG_INVALID_PARSER_ID;
    size_t               tail_start_pos     = 0;
    size_t               tail_end           = 0;
    size_t               tail_invalid_count = 0;

    // what the entries were built from
    const common_peg_arena * arena      = nullptr;
    common_peg_parse_flags   flags      = COMMON_PEG_PARSE_FLAG_NONE;
    size_t                   input_size = 0;

    void reset();

    void clear_tail() { tail_parser_id = COMMON_PEG_INVALID_PARSER_ID; }
    bool has_tail() const { return tail_parser_id != COMMON_PEG_INVALID_PARSER_ID; }
};

class common_peg_arena;

// Parser variants
struct common_peg_epsilon_parser {};

struct common_peg_start_parser {};

struct common_peg_end_parser {};

struct common_peg_literal_parser {
    std::string literal;
};

struct common_peg_token_parser {
    llama_token token;
    std::string piece;
};

// Matches one token that is not one of the tokens
struct common_peg_token_not_parser {
    std::vector<llama_token> tokens;
};

struct common_peg_sequence_parser {
    std::vector<common_peg_parser_id> children;
};

struct common_peg_choice_parser {
    std::vector<common_peg_parser_id> children;
};

struct common_peg_repetition_parser {
    common_peg_parser_id child;
    int min_count;
    int max_count;  // -1 for unbounded
};

struct common_peg_and_parser {
    common_peg_parser_id child;
};

struct common_peg_not_parser {
    common_peg_parser_id child;
};

struct common_peg_any_parser {};

struct common_peg_space_parser {};

struct common_peg_chars_parser {
    struct char_range {
        uint32_t start;
        uint32_t end;
        bool contains(uint32_t codepoint) const { return codepoint >= start && codepoint <= end; }
    };

    std::string pattern;
    std::vector<char_range> ranges;
    bool negated;
    int min_count;
    int max_count;  // -1 for unbounded
};

struct common_peg_string_parser {
    char delimiter;
};

// A delimiter an until parser stops at, and the parser that follows it when the delimiter is consumed
struct common_peg_until_branch {
    common_peg_parser_id delimiter;
    common_peg_parser_id rest = COMMON_PEG_INVALID_PARSER_ID;
};

struct common_peg_until_parser {
    std::vector<common_peg_until_branch> branches;
    bool                                 include  = false; // consume the first delimiter and parse the rest of its branch
    bool                                 optional = false; // with include, the input may end before any delimiter
    common_peg_parser_id                 content  = COMMON_PEG_INVALID_PARSER_ID; // with include, parsed up to the delimiter
    common_trie                          matcher;          // each pattern valued by its branch
};

struct common_peg_schema_parser {
    common_peg_parser_id child;
    std::string name;
    common_chat_schema_document_ptr doc;  // owns node
    const common_chat_schema * node = nullptr;

    // Indicates if the GBNF should accept a raw string that matches the schema.
    bool raw;
};

struct common_peg_rule_parser {
    std::string name;
    common_peg_parser_id child;
    bool trigger;
    // set when the rule has a start and rest, the lazy grammar scans for the start
    common_peg_parser_id start = COMMON_PEG_INVALID_PARSER_ID;
    common_peg_parser_id rest  = COMMON_PEG_INVALID_PARSER_ID;
};

struct common_peg_ref_parser {
    std::string name;
};

struct common_peg_atomic_parser {
    common_peg_parser_id child;
};

struct common_peg_tag_parser {
    common_peg_parser_id child;
    std::string tag;
};

struct common_peg_gbnf_parser {
    common_peg_parser_id child;
    std::string grammar;
};

// Variant holding all parser types
using common_peg_parser_variant = std::variant<
    common_peg_epsilon_parser,
    common_peg_start_parser,
    common_peg_end_parser,
    common_peg_literal_parser,
    common_peg_token_parser,
    common_peg_token_not_parser,
    common_peg_sequence_parser,
    common_peg_choice_parser,
    common_peg_repetition_parser,
    common_peg_and_parser,
    common_peg_not_parser,
    common_peg_any_parser,
    common_peg_space_parser,
    common_peg_chars_parser,
    common_peg_string_parser,
    common_peg_until_parser,
    common_peg_schema_parser,
    common_peg_rule_parser,
    common_peg_ref_parser,
    common_peg_atomic_parser,
    common_peg_tag_parser,
    common_peg_gbnf_parser
>;

class common_peg_arena {
    std::vector<common_peg_parser_variant> parsers_;
    std::unordered_map<std::string, common_peg_parser_id> rules_;
    common_peg_parser_id root_ = COMMON_PEG_INVALID_PARSER_ID;
    common_peg_tokens tokens_;

  public:
    const common_peg_parser_variant & get(common_peg_parser_id id) const { return parsers_.at(id); }
    common_peg_parser_variant & get(common_peg_parser_id id) { return parsers_.at(id); }

    size_t size() const { return parsers_.size(); }
    bool empty() const { return parsers_.empty(); }

    common_peg_parser_id get_rule(const std::string & name) const;
    bool has_rule(const std::string & name) const { return rules_.find(name) != rules_.end(); }

    common_peg_parser_id root() const { return root_; }
    void set_root(common_peg_parser_id id) { root_ = id; }

    const common_peg_tokens & tokens() const { return tokens_; }

    common_peg_parse_result parse(common_peg_parse_context & ctx, size_t start = 0) const;
    common_peg_parse_result parse(common_peg_parser_id id, common_peg_parse_context & ctx, size_t start) const;

    // Parses the whole input from the root, reusing what memo kept from earlier parses of a prefix of the input.
    // The input of ctx may only grow between calls with the same memo, and ctx keeps the AST nodes memo references.
    common_peg_parse_result parse_streaming(common_peg_parse_context & ctx, common_peg_stream_memo & memo) const;

    // When the last parse_streaming ended in one open leaf scan and nothing else looked at the end of the input, continues only that scan over the appended input. Returns true with the new end of the parse if the scan is still open and is still the only thing that looked at the end, so a full parse would give the same AST with the open nodes extended to new_end. Returns false when the caller must call parse_streaming.
    bool try_extend_tail(common_peg_parse_context & ctx, common_peg_stream_memo & memo, size_t & new_end) const;

    void resolve_refs();

    void build_grammar(const common_grammar_builder & builder, bool lazy = false) const;

    std::string dump(common_peg_parser_id id) const;

    friend class common_peg_parser_builder;

  private:
    std::string dump_impl(common_peg_parser_id id, std::set<common_peg_parser_id> & visited) const;

    common_peg_parser_id add_parser(common_peg_parser_variant parser);
    void add_rule(const std::string & name, common_peg_parser_id id);

    common_peg_parser_id resolve_ref(common_peg_parser_id id);
};

class common_peg_parser_builder {
    common_peg_arena arena_;

    common_peg_parser wrap(common_peg_parser_id id) { return common_peg_parser(id, *this); }
    common_peg_parser add(const common_peg_parser_variant & p) { return wrap(arena_.add_parser(p)); }

  public:
    common_peg_parser_builder();
    explicit common_peg_parser_builder(common_peg_tokens tokens);

    // Match nothing, always succeed.
    //   S -> ε
    common_peg_parser eps() { return add(common_peg_epsilon_parser{}); }

    // Matches the start of the input.
    //   S -> ^
    common_peg_parser start() { return add(common_peg_start_parser{}); }

    // Matches the end of the input.
    //   S -> $
    common_peg_parser end() { return add(common_peg_end_parser{}); }

    // Matches an exact literal string.
    //   S -> "hello"
    common_peg_parser literal(const std::string & literal) { return add(common_peg_literal_parser{literal}); }

    // Matches a token. Falls back to a literal if the token is not registered with the builder.
    //   S -> <[token-id]>
    common_peg_parser token(const std::string & piece);

    // Matches one of the tokens. With negate, matches one token that is not in the set.
    // A negated set may only name tokens registered with the builder.
    //   S -> <[id1]> | <[id2]> | ...  or  !<[id1,id2,...]>
    common_peg_parser token(const std::vector<std::string> & pieces, bool negate = false);
    common_peg_parser token(std::initializer_list<std::string> pieces, bool negate = false) { return token(std::vector<std::string>(pieces), negate); }

    // Matches a sequence of parsers in order, all must succeed.
    //   S -> A B C
    common_peg_parser sequence() { return add(common_peg_sequence_parser{}); }
    common_peg_parser sequence(const std::vector<common_peg_parser_id> & parsers);
    common_peg_parser sequence(const std::vector<common_peg_parser> & parsers);
    common_peg_parser sequence(std::initializer_list<common_peg_parser> parsers);

    // Matches the first parser that succeeds from a list of alternatives.
    //   S -> A | B | C
    common_peg_parser choice() { return add(common_peg_choice_parser{}); }
    common_peg_parser choice(const std::vector<common_peg_parser_id> & parsers);
    common_peg_parser choice(const std::vector<common_peg_parser> & parsers);
    common_peg_parser choice(std::initializer_list<common_peg_parser> parsers);

    // Matches one or more repetitions of a parser.
    //   S -> A+
    common_peg_parser one_or_more(const common_peg_parser & p) { return repeat(p, 1, -1); }

    // Matches zero or more repetitions of a parser, always succeeds.
    //   S -> A*
    common_peg_parser zero_or_more(const common_peg_parser & p) { return repeat(p, 0, -1); }

    // Matches zero or one occurrence of a parser, always succeeds.
    //   S -> A?
    common_peg_parser optional(const common_peg_parser & p) { return repeat(p, 0, 1); }

    // Positive lookahead: succeeds if child parser succeeds, consumes no input.
    //   S -> &A
    common_peg_parser peek(const common_peg_parser & p) { return add(common_peg_and_parser{p}); }

    // Negative lookahead: succeeds if child parser fails, consumes no input.
    //   S -> !A
    common_peg_parser negate(const common_peg_parser & p) { return add(common_peg_not_parser{p}); }

    // Matches any single character.
    //   S -> .
    common_peg_parser any() { return add(common_peg_any_parser{}); }

    // Matches between min and max repetitions of characters from a character class.
    //   S -> [a-z]{m,n}
    //
    // Use -1 for max to represent unbounded repetition (equivalent to {m,})
    common_peg_parser chars(const std::string & classes, int min = 1, int max = -1);

    // Creates a lightweight reference to a named rule (resolved during build()).
    // Use this for forward references in recursive grammars.
    //   expr_ref -> expr
    common_peg_parser ref(const std::string & name) { return add(common_peg_ref_parser{name}); }

    // Matches zero or more whitespace characters (space, tab, newline).
    //   S -> [ \t\n]*
    common_peg_parser space() { return add(common_peg_space_parser{}); }

    // Matches all characters until a delimiter is found (delimiter not consumed).
    // Invalid UTF-8 is consumed and recorded on the AST nodes.
    //   S -> (!delim .)*
    common_peg_parser until(const std::string & delimiter) { return until_one_of({delimiter}); }

    // Matches all characters until one of the delimiters in the list is found (delimiter not consumed).
    //   S -> (!delim .)*
    common_peg_parser until_one_of(const std::vector<std::string> & delimiters);

    // Matches all characters until the delimiter is found (delimiter not consumed).
    // The delimiter may only be a sequence of literals, tokens, and choices of them. Tags and atomics may wrap them.
    //   S -> (!delim .)*
    common_peg_parser until(const common_peg_parser & delimiter);

    // Matches everything
    //   S -> .*
    common_peg_parser rest() { return until_one_of({}); }

    // Matches content, then the first delimiter, then the rest of the branch of that delimiter.
    // Branches must not share a delimiter. With optional, the input may end before any delimiter.
    //   S -> C (D1 R1 | D2 R2 | ...)
    common_peg_parser through(const common_peg_parser & content, const std::vector<common_peg_until_branch> & branches, bool optional = false);
    common_peg_parser through(const common_peg_parser & content, std::initializer_list<common_peg_until_branch> branches, bool optional = false) { return through(content, std::vector<common_peg_until_branch>(branches), optional); }
    common_peg_parser through(const common_peg_parser & content, const common_peg_parser & delimiter) { return through(content, { { delimiter } }); }
    common_peg_parser through(const common_peg_parser & content, const std::string & delimiter) { return through(content, literal(delimiter)); }

    // Matches between min and max repetitions of a parser (inclusive).
    //   S -> A{m,n}
    // Use -1 for max to represent unbounded repetition (equivalent to {m,})
    common_peg_parser repeat(const common_peg_parser & p, int min, int max) { return add(common_peg_repetition_parser{p, min,max}); }

    // Matches exactly n repetitions of a parser.
    //   S -> A{n}
    common_peg_parser repeat(const common_peg_parser & p, int n) { return repeat(p, n, n); }

    // Matches a double-quoted string: '"' content '"' space
    common_peg_parser double_quoted_string();

    // Matches a single-quoted string: "'" content "'" space
    common_peg_parser single_quoted_string();

    // Matches a string that accepts both double-quoted and single-quoted styles.
    common_peg_parser quoted_string();

    // Matches string content without the surrounding delimiter.
    common_peg_parser string_content(char delimiter);

    // Creates a complete JSON parser supporting objects, arrays, strings, numbers, booleans, and null.
    //   value -> object | array | string | number | true | false | null
    common_peg_parser json();
    common_peg_parser json_object();
    common_peg_parser json_string();
    common_peg_parser json_array();
    common_peg_parser json_number();
    common_peg_parser json_bool();
    common_peg_parser json_null();

    // Matches a JSON object member with a key and associated parser as the
    // value.
    common_peg_parser json_member(const std::string & key, const common_peg_parser & p);

    // Creates a complete Python format parser supporting dicts, arrays, strings, numbers, booleans, and None.
    // Differs from JSON: uses True/False/None, accepts both single and double-quoted strings.
    //   value -> dict | array | string | number | True | False | None
    common_peg_parser python_value();
    common_peg_parser python_dict();
    common_peg_parser python_string();
    common_peg_parser python_array();
    common_peg_parser python_number();
    common_peg_parser python_bool();
    common_peg_parser python_null();

    // A marker, i.e. text delimited by a pair of <> or []
    common_peg_parser marker();

    // Wraps a parser with the schema its GBNF is generated from, a node of the document that owns it
    common_peg_parser schema(const common_peg_parser & p, const std::string & name, common_chat_schema_document_ptr doc, const common_chat_schema & node, bool raw = false);

    // Parses the JSON schema into a document of its own
    common_peg_parser schema(const common_peg_parser & p, const std::string & name, const common_json & schema, bool raw = false);

    // Creates a named rule, stores it in the grammar, and returns a ref.
    // If trigger=true, marks this rule as an entry point for lazy grammar generation.
    //   auto json = p.rule("json", json_obj | json_arr | ...)
    common_peg_parser rule(const std::string & name, const common_peg_parser & p, bool trigger = false);

    // Creates a named rule using a builder function, and returns a ref.
    // If trigger=true, marks this rule as an entry point for lazy grammar generation.
    //   auto json = p.rule("json", [&]() { return json_object() | json_array() | ... })
    common_peg_parser rule(const std::string & name, const std::function<common_peg_parser()> & builder, bool trigger = false);

    // Creates a trigger rule. When generating a lazy grammar from the parser,
    // only trigger rules and descendents are emitted.
    common_peg_parser trigger_rule(const std::string & name, const common_peg_parser & p) { return rule(name, p, true); }
    common_peg_parser trigger_rule(const std::string & name, const std::function<common_peg_parser()> & builder) { return rule(name, builder, true); }

    // Creates a trigger rule that matches start followed by rest. A lazy grammar scans for the start of any such rule, then only allows its rest.
    // The start has the same limits as an until() delimiter.
    common_peg_parser trigger_rule(const std::string & name, const common_peg_parser & start, const common_peg_parser & rest);

    // Creates an atomic parser. Atomic parsers do not create an AST node if
    // the child results in a partial parse, i.e. NEEDS_MORE_INPUT. This is
    // intended for situations where partial output is undesirable.
    common_peg_parser atomic(const common_peg_parser & p) { return add(common_peg_atomic_parser{p}); }

    // Tags create nodes in the generated AST for semantic purposes.
    // Unlike rules, you can tag multiple nodes with the same tag.
    common_peg_parser tag(const std::string & tag, const common_peg_parser & p) { return add(common_peg_tag_parser{p.id(), tag}); }

    // Wraps a child parser but emits a custom GBNF grammar string instead of
    // the child's grammar. Parsing delegates entirely to the child.
    common_peg_parser gbnf(const common_peg_parser & p, const std::string & grammar) { return add(common_peg_gbnf_parser{p, grammar}); }

    void set_root(const common_peg_parser & p);

    common_peg_arena build();
};

// Helper function for building parsers
common_peg_arena build_peg_parser(const std::function<common_peg_parser(common_peg_parser_builder & builder)> & fn);
