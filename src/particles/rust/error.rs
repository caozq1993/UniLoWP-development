use std::fmt;

#[derive(Debug, Clone)]
pub enum Error {
    Argument(String),
    State(String),
    Numeric(String),
    Alloc(String),
    Panic(String),
    Unimplemented(String),
}

impl Error {
    pub fn argument(message: impl Into<String>) -> Self {
        Self::Argument(message.into())
    }

    pub fn state(message: impl Into<String>) -> Self {
        Self::State(message.into())
    }

    pub fn numeric(message: impl Into<String>) -> Self {
        Self::Numeric(message.into())
    }

    pub fn unimplemented(message: impl Into<String>) -> Self {
        Self::Unimplemented(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Argument(m) => write!(f, "{m}"),
            Self::State(m) => write!(f, "{m}"),
            Self::Numeric(m) => write!(f, "{m}"),
            Self::Alloc(m) => write!(f, "{m}"),
            Self::Panic(m) => write!(f, "{m}"),
            Self::Unimplemented(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
