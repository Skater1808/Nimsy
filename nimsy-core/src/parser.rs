use miette::Result;

use crate::ast::{BinOp, Expr, Program, Stmt, Type};
use crate::error::NimsyError;
use crate::span::Span;
use crate::token::{Token, TokenKind};

pub struct Parser<'source> {
    tokens: Vec<Token>,
    _source: &'source str,
    pos: usize,
}

impl<'source> Parser<'source> {
    pub fn new(tokens: Vec<Token>, source: &'source str) -> Self {
        Self {
            tokens,
            _source: source,
            pos: 0,
        }
    }

    pub fn parse(mut self) -> Result<Program> {
        let mut stmts = Vec::new();
        self.skip_newlines();

        while !self.check(&TokenKind::Eof) {
            stmts.push(self.stmt()?);
            self.skip_newlines();
        }

        Ok(Program { stmts })
    }

    fn stmt(&mut self) -> Result<Stmt> {
        if self.match_kind(&TokenKind::Let) {
            self.let_stmt()
        } else {
            let expr = self.expr()?;
            Ok(Stmt::Expr(expr))
        }
    }

    fn let_stmt(&mut self) -> Result<Stmt> {
        let start = self.previous().span.start;
        let name = self.expect_ident()?;
        self.expect(&TokenKind::Colon)?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Assign)?;
        let value = self.expr()?;
        let span = Span::new(start, value.span().end);
        Ok(Stmt::Let { name, ty, value, span })
    }

    fn parse_type(&mut self) -> Result<Type> {
        let token = self.advance();
        match token.kind {
            TokenKind::IntType => Ok(Type::Int),
            TokenKind::FloatType => Ok(Type::Float),
            TokenKind::TensorType => {
                self.expect(&TokenKind::LBracket)?;
                let mut dims = Vec::new();
                loop {
                    dims.push(self.expect_int()? as usize);
                    if self.match_kind(&TokenKind::Comma) {
                        continue;
                    }
                    break;
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(Type::Tensor { dims })
            }
            _ => Err(NimsyError::Parser {
                message: format!("expected type, found {}", token.kind),
                span: token.span.label(),
            }
            .into()),
        }
    }

    fn expr(&mut self) -> Result<Expr> {
        self.matmul_expr()
    }

    fn matmul_expr(&mut self) -> Result<Expr> {
        let mut left = self.add_expr()?;
        while self.match_kind(&TokenKind::MatMul) {
            let op_span = self.previous().span;
            let right = self.add_expr()?;
            let span = left.span().merge(right.span()).merge(op_span);
            left = Expr::MatMul {
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn add_expr(&mut self) -> Result<Expr> {
        let mut left = self.mul_expr()?;
        while let Some(op) = self.match_bin_op(&[TokenKind::Plus, TokenKind::Minus]) {
            let op_span = self.previous().span;
            let right = self.mul_expr()?;
            let span = left.span().merge(right.span()).merge(op_span);
            left = Expr::BinOp {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn mul_expr(&mut self) -> Result<Expr> {
        let mut left = self.unary_expr()?;
        while let Some(op) = self.match_bin_op(&[TokenKind::Star, TokenKind::Slash]) {
            let op_span = self.previous().span;
            let right = self.unary_expr()?;
            let span = left.span().merge(right.span()).merge(op_span);
            left = Expr::BinOp {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn unary_expr(&mut self) -> Result<Expr> {
        if self.match_kind(&TokenKind::Minus) {
            let op_span = self.previous().span;
            let inner = self.unary_expr()?;
            let inner_span = inner.span();
            return Ok(Expr::BinOp {
                op: BinOp::Sub,
                left: Box::new(Expr::IntLit {
                    value: 0,
                    span: op_span,
                }),
                right: Box::new(inner),
                span: op_span.merge(inner_span),
            });
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr> {
        let token = self.advance();
        match token.kind {
            TokenKind::Int(value) => Ok(Expr::IntLit {
                value,
                span: token.span,
            }),
            TokenKind::Float(value) => Ok(Expr::FloatLit {
                value,
                span: token.span,
            }),
            TokenKind::Ident(name) => {
                if self.match_kind(&TokenKind::LParen) {
                    let args = self.parse_call_args()?;
                    self.expect(&TokenKind::RParen)?;
                    Ok(Expr::Call {
                        name,
                        args,
                        span: token.span.merge(self.previous().span),
                    })
                } else {
                    Ok(Expr::Ident {
                        name,
                        span: token.span,
                    })
                }
            }
            TokenKind::LParen => {
                let expr = self.expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            _ => Err(NimsyError::Parser {
                message: format!("unexpected token in expression: {}", token.kind),
                span: token.span.label(),
            }
            .into()),
        }
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>> {
        if self.check(&TokenKind::RParen) {
            return Ok(Vec::new());
        }
        let mut args = vec![self.expr()?];
        while self.match_kind(&TokenKind::Comma) {
            args.push(self.expr()?);
        }
        Ok(args)
    }

    fn match_bin_op(&mut self, kinds: &[TokenKind]) -> Option<BinOp> {
        for kind in kinds {
            if self.match_kind(kind) {
                return Some(match kind {
                    TokenKind::Plus => BinOp::Add,
                    TokenKind::Minus => BinOp::Sub,
                    TokenKind::Star => BinOp::Mul,
                    TokenKind::Slash => BinOp::Div,
                    _ => unreachable!(),
                });
            }
        }
        None
    }

    fn expect_ident(&mut self) -> Result<String> {
        let token = self.advance();
        match token.kind {
            TokenKind::Ident(name) => Ok(name),
            _ => Err(NimsyError::Parser {
                message: "expected identifier".into(),
                span: token.span.label(),
            }
            .into()),
        }
    }

    fn expect_int(&mut self) -> Result<i64> {
        let token = self.advance();
        match token.kind {
            TokenKind::Int(value) => Ok(value),
            _ => Err(NimsyError::Parser {
                message: "expected integer dimension".into(),
                span: token.span.label(),
            }
            .into()),
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<()> {
        if self.check(kind) {
            self.advance();
            Ok(())
        } else {
            let token = self.peek().clone();
            Err(NimsyError::Parser {
                message: format!("expected {kind}, found {}", token.kind),
                span: token.span.label(),
            }
            .into())
        }
    }

    fn match_kind(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn check(&self, kind: &TokenKind) -> bool {
        self.peek().kind == *kind
    }

    fn advance(&mut self) -> Token {
        if !self.is_at_end() {
            self.pos += 1;
        }
        self.previous()
    }

    fn previous(&self) -> Token {
        self.tokens[self.pos.saturating_sub(1)].clone()
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn is_at_end(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    fn skip_newlines(&mut self) {
        while self.match_kind(&TokenKind::Newline) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;

    fn parse_source(source: &str) -> Program {
        let tokens = Lexer::new(source, "test.nim").tokenize().unwrap();
        Parser::new(tokens, source).parse().unwrap()
    }

    #[test]
    fn parses_matmul_program() {
        let source = "let a: Tensor[3, 4] = zeros()\nlet b: Tensor[4, 2] = ones()\nlet c: Tensor[3, 2] = a @ b\n";
        let program = parse_source(source);
        assert_eq!(program.stmts.len(), 3);
        match &program.stmts[2] {
            Stmt::Let { value, ty, .. } => {
                assert!(matches!(value, Expr::MatMul { .. }));
                assert_eq!(ty, &Type::Tensor { dims: vec![3, 2] });
            }
            _ => panic!("expected let"),
        }
    }
}
