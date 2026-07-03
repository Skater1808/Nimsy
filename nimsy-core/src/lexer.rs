use miette::{miette, Result};

use crate::error::NimsyError;
use crate::span::Span;
use crate::token::{Token, TokenKind};

const KEYWORDS: &[(&str, TokenKind)] = &[
    ("let", TokenKind::Let),
    ("class", TokenKind::Class),
    ("def", TokenKind::Def),
    ("if", TokenKind::If),
    ("else", TokenKind::Else),
    ("return", TokenKind::Return),
    ("import", TokenKind::Import),
    ("stream", TokenKind::Stream),
    ("true", TokenKind::True),
    ("false", TokenKind::False),
    ("Int", TokenKind::IntType),
    ("Float", TokenKind::FloatType),
    ("Tensor", TokenKind::TensorType),
];

pub struct Lexer<'source> {
    source: &'source str,
    filename: &'source str,
    chars: Vec<(usize, char)>,
    pos: usize,
    indent_stack: Vec<usize>,
    pending_dedents: usize,
    at_line_start: bool,
}

impl<'source> Lexer<'source> {
    pub fn new(source: &'source str, filename: &'source str) -> Self {
        Self {
            source,
            filename,
            chars: source.char_indices().collect(),
            pos: 0,
            indent_stack: vec![0],
            pending_dedents: 0,
            at_line_start: true,
        }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>> {
        let mut tokens = Vec::new();

        while self.pos < self.chars.len() || self.pending_dedents > 0 {
            if self.pending_dedents > 0 {
                self.pending_dedents -= 1;
                tokens.push(Token::new(
                    TokenKind::Dedent,
                    Span::new(self.current_offset(), self.current_offset()),
                ));
                continue;
            }

            if self.at_line_start {
                loop {
                    if self.is_eof() {
                        break;
                    }

                    let indent = self.measure_indent()?;

                    if self.is_eof() {
                        break;
                    }

                    if self.peek_char().map(|(_, c)| c) == Some('#') {
                        self.skip_comment();
                        self.consume_newline_if_present();
                        continue;
                    }

                    if matches!(
                        self.peek_char().map(|(_, c)| c),
                        Some('\n') | Some('\r')
                    ) {
                        self.consume_newline_if_present();
                        continue;
                    }

                    let current = *self.indent_stack.last().unwrap();

                    if indent > current {
                        self.indent_stack.push(indent);
                        tokens.push(Token::new(
                            TokenKind::Indent,
                            Span::new(self.line_start_offset(), self.current_offset()),
                        ));
                    } else if indent < current {
                        while self.indent_stack.last().copied().unwrap_or(0) > indent {
                            self.indent_stack.pop();
                            self.pending_dedents += 1;
                        }
                        if *self.indent_stack.last().unwrap_or(&0) != indent {
                            return Err(NimsyError::Lexer {
                                message: format!(
                                    "inconsistent indentation in '{}'",
                                    self.filename
                                ),
                                span: Span::new(
                                    self.line_start_offset(),
                                    self.current_offset(),
                                )
                                .label(),
                            }
                            .into());
                        }
                        continue;
                    }

                    self.at_line_start = false;
                    break;
                }

                if self.is_eof() {
                    break;
                }
            }

            if self.is_eof() {
                break;
            }

            let (start, ch) = self.peek_char().unwrap();
            let token = match ch {
                '#' => {
                    self.skip_comment();
                    continue;
                }
                '\n' | '\r' => {
                    self.consume_char();
                    if ch == '\r' && self.peek_char().map(|(_, c)| c) == Some('\n') {
                        self.consume_char();
                    }
                    self.at_line_start = true;
                    Token::new(TokenKind::Newline, Span::new(start, self.current_offset()))
                }
                '@' => {
                    self.consume_char();
                    Token::new(TokenKind::MatMul, Span::new(start, self.current_offset()))
                }
                '+' => {
                    self.consume_char();
                    Token::new(TokenKind::Plus, Span::new(start, self.current_offset()))
                }
                '-' => {
                    self.consume_char();
                    Token::new(TokenKind::Minus, Span::new(start, self.current_offset()))
                }
                '*' => {
                    self.consume_char();
                    Token::new(TokenKind::Star, Span::new(start, self.current_offset()))
                }
                '/' => {
                    self.consume_char();
                    Token::new(TokenKind::Slash, Span::new(start, self.current_offset()))
                }
                '=' => {
                    self.consume_char();
                    Token::new(TokenKind::Assign, Span::new(start, self.current_offset()))
                }
                ':' => {
                    self.consume_char();
                    Token::new(TokenKind::Colon, Span::new(start, self.current_offset()))
                }
                ',' => {
                    self.consume_char();
                    Token::new(TokenKind::Comma, Span::new(start, self.current_offset()))
                }
                '(' => {
                    self.consume_char();
                    Token::new(TokenKind::LParen, Span::new(start, self.current_offset()))
                }
                ')' => {
                    self.consume_char();
                    Token::new(TokenKind::RParen, Span::new(start, self.current_offset()))
                }
                '[' => {
                    self.consume_char();
                    Token::new(TokenKind::LBracket, Span::new(start, self.current_offset()))
                }
                ']' => {
                    self.consume_char();
                    Token::new(TokenKind::RBracket, Span::new(start, self.current_offset()))
                }
                c if c.is_ascii_digit() => self.lex_number(start)?,
                c if is_ident_start(c) => self.lex_ident_or_keyword(start)?,
                c if c.is_whitespace() => {
                    self.consume_char();
                    continue;
                }
                _ => {
                    return Err(NimsyError::Lexer {
                        message: format!("unexpected character '{ch}'"),
                        span: Span::new(start, start + ch.len_utf8()).label(),
                    }
                    .into());
                }
            };

            tokens.push(token);
        }

        while self.indent_stack.len() > 1 {
            self.indent_stack.pop();
            tokens.push(Token::new(
                TokenKind::Dedent,
                Span::new(self.current_offset(), self.current_offset()),
            ));
        }

        tokens.push(Token::new(
            TokenKind::Eof,
            Span::new(self.source.len(), self.source.len()),
        ));
        Ok(tokens)
    }

    fn lex_number(&mut self, start: usize) -> Result<Token> {
        let mut is_float = false;
        while let Some((_, ch)) = self.peek_char() {
            if ch.is_ascii_digit() {
                self.consume_char();
            } else if ch == '.' && !is_float {
                if self
                    .chars
                    .get(self.pos + 1)
                    .map(|(_, c)| c.is_ascii_digit())
                    .unwrap_or(false)
                {
                    is_float = true;
                    self.consume_char();
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        let text = &self.source[start..self.current_offset()];
        let kind = if is_float {
            let value: f64 = text.parse().map_err(|_| {
                miette!("invalid float literal '{text}' at {}", Span::new(start, self.current_offset()))
            })?;
            TokenKind::Float(value)
        } else {
            let value: i64 = text.parse().map_err(|_| {
                miette!("invalid integer literal '{text}' at {}", Span::new(start, self.current_offset()))
            })?;
            TokenKind::Int(value)
        };

        Ok(Token::new(kind, Span::new(start, self.current_offset())))
    }

    fn lex_ident_or_keyword(&mut self, start: usize) -> Result<Token> {
        self.consume_char();
        while let Some((_, ch)) = self.peek_char() {
            if is_ident_continue(ch) {
                self.consume_char();
            } else {
                break;
            }
        }

        let text = &self.source[start..self.current_offset()];
        let kind = keyword_kind(text).unwrap_or_else(|| TokenKind::Ident(text.to_string()));
        Ok(Token::new(kind, Span::new(start, self.current_offset())))
    }

    fn measure_indent(&mut self) -> Result<usize> {
        let mut indent = 0;
        while let Some((_, ch)) = self.peek_char() {
            match ch {
                ' ' => {
                    indent += 1;
                    self.consume_char();
                }
                '\t' => {
                    indent += 4;
                    self.consume_char();
                }
                _ => break,
            }
        }
        Ok(indent)
    }

    fn skip_comment(&mut self) {
        while let Some((_, ch)) = self.peek_char() {
            if ch == '\n' || ch == '\r' {
                break;
            }
            self.consume_char();
        }
    }

    fn consume_newline_if_present(&mut self) {
        if self.peek_char().map(|(_, c)| c) == Some('\r') {
            self.consume_char();
        }
        if self.peek_char().map(|(_, c)| c) == Some('\n') {
            self.consume_char();
        }
    }

    fn peek_char(&self) -> Option<(usize, char)> {
        self.chars.get(self.pos).copied()
    }

    fn consume_char(&mut self) {
        if self.pos < self.chars.len() {
            self.pos += 1;
        }
    }

    fn current_offset(&self) -> usize {
        if self.pos == 0 {
            0
        } else if self.pos >= self.chars.len() {
            self.source.len()
        } else {
            self.chars[self.pos].0
        }
    }

    fn line_start_offset(&self) -> usize {
        self.peek_char().map(|(i, _)| i).unwrap_or(self.source.len())
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.chars.len()
    }
}

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn keyword_kind(text: &str) -> Option<TokenKind> {
    KEYWORDS
        .iter()
        .find(|(kw, _)| *kw == text)
        .map(|(_, kind)| kind.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_simple_program() {
        let source = "let a: Tensor[3, 4] = zeros()\n";
        let tokens = Lexer::new(source, "test.nim").tokenize().unwrap();
        let kinds: Vec<_> = tokens.iter().map(|t| t.kind.clone()).collect();
        assert!(kinds.contains(&TokenKind::Let));
        assert!(kinds.contains(&TokenKind::MatMul) || kinds.contains(&TokenKind::Assign));
        assert!(matches!(kinds.last(), Some(TokenKind::Eof)));
    }

    #[test]
    fn lexes_matmul_operator() {
        let source = "a @ b\n";
        let tokens = Lexer::new(source, "test.nim").tokenize().unwrap();
        assert!(tokens.iter().any(|t| t.kind == TokenKind::MatMul));
    }

    #[test]
    fn lexes_indentation() {
        let source = "let x: Int = 1\n    let y: Int = 2\n";
        let tokens = Lexer::new(source, "test.nim").tokenize().unwrap();
        assert!(tokens.iter().any(|t| t.kind == TokenKind::Indent));
        assert!(tokens.iter().any(|t| t.kind == TokenKind::Dedent));
    }
}
