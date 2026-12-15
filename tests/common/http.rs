use lazy_vllm::engine::Engine;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};

pub fn start(engine: Engine) -> SocketAddr {
    let s = lazy_vllm::server::bind(engine, "127.0.0.1:0").unwrap();
    let addr = s.addr();
    std::thread::spawn(move || s.run());
    addr
}

pub fn send(addr: SocketAddr, method: &str, path: &str, body: &str) -> TcpStream {
    let mut c = TcpStream::connect(addr).unwrap();
    write!(c, "{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    c
}

pub fn call(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut c = send(addr, method, path, body);
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body.to_string())
}

pub fn json(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, serde_json::Value) {
    let (code, b) = call(addr, method, path, body);
    (code, serde_json::from_str(&b).unwrap_or(serde_json::Value::Null))
}
