//! Safe wrapper over the C++ shim in `shim/qnn_shim.cpp`.
use std::ffi::{c_char, c_int, c_void, CStr, CString};

extern "C" {
    fn qs_init(backend: *const c_char, system: *const c_char, burst: c_int, burst_status: *mut c_int) -> c_int;
    fn qs_load(path: *const c_char) -> *mut c_void;
    fn qs_count(h: *mut c_void, output: c_int) -> c_int;
    fn qs_name(h: *mut c_void, output: c_int, i: c_int) -> *const c_char;
    fn qs_bytes(h: *mut c_void, output: c_int, i: c_int) -> u64;
    fn qs_dtype(h: *mut c_void, output: c_int, i: c_int) -> u32;
    fn qs_execute(h: *mut c_void, inputs: *mut *mut c_void, outputs: *mut *mut c_void) -> c_int;
    fn qs_free(h: *mut c_void);
}

/// Loads the NPU backend. Returns whether the high-performance mode was applied.
pub fn init(backend_lib: &str, system_lib: &str, burst: bool) -> Result<bool, String> {
    let (b, s) = (CString::new(backend_lib).unwrap(), CString::new(system_lib).unwrap());
    let mut status: c_int = 1;
    let rc = unsafe { qs_init(b.as_ptr(), s.as_ptr(), burst as c_int, &mut status) };
    if rc != 0 {
        return Err(format!("QNN backend init failed (step {rc})"));
    }
    Ok(status == 0)
}

/// QNN_DATATYPE_FLOAT_16
pub const FLOAT16: u32 = 0x0216;

#[derive(Debug, Clone)]
pub struct Port {
    pub name: String,
    pub bytes: usize,
    /// QNN data type code
    pub dtype: u32,
}

pub struct Model {
    handle: *mut c_void,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
}

impl Model {
    pub fn load(path: &str) -> Result<Self, String> {
        let c = CString::new(path).unwrap();
        let handle = unsafe { qs_load(c.as_ptr()) };
        if handle.is_null() {
            return Err(format!("could not load {path} on the NPU"));
        }
        let ports = |output: c_int| -> Vec<Port> {
            (0..unsafe { qs_count(handle, output) })
                .map(|i| Port {
                    name: unsafe { CStr::from_ptr(qs_name(handle, output, i)) }.to_string_lossy().into_owned(),
                    bytes: unsafe { qs_bytes(handle, output, i) } as usize,
                    dtype: unsafe { qs_dtype(handle, output, i) },
                })
                .collect()
        };
        Ok(Model { handle, inputs: ports(0), outputs: ports(1) })
    }

    pub fn input(&self, name: &str) -> Result<usize, String> {
        self.inputs.iter().position(|p| p.name == name).ok_or_else(|| format!("model has no input '{name}'"))
    }

    pub fn output(&self, name: &str) -> Result<usize, String> {
        self.outputs.iter().position(|p| p.name == name).ok_or_else(|| format!("model has no output '{name}'"))
    }

    /// Runs the graph. Every buffer must be exactly as long as its port.
    pub fn execute(&self, inputs: &[&[u8]], outputs: &mut [&mut [u8]]) -> Result<(), String> {
        if inputs.len() != self.inputs.len() || outputs.len() != self.outputs.len() {
            return Err("wrong number of buffers".into());
        }
        for (b, p) in inputs.iter().zip(&self.inputs) {
            if b.len() != p.bytes {
                return Err(format!("input '{}' needs {} bytes, got {}", p.name, p.bytes, b.len()));
            }
        }
        for (b, p) in outputs.iter().zip(&self.outputs) {
            if b.len() != p.bytes {
                return Err(format!("output '{}' needs {} bytes, got {}", p.name, p.bytes, b.len()));
            }
        }
        let mut ins: Vec<*mut c_void> = inputs.iter().map(|b| b.as_ptr() as *mut c_void).collect();
        let mut outs: Vec<*mut c_void> = outputs.iter_mut().map(|b| b.as_mut_ptr() as *mut c_void).collect();
        let rc = unsafe { qs_execute(self.handle, ins.as_mut_ptr(), outs.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("NPU execution failed (QNN error {rc})"));
        }
        Ok(())
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { qs_free(self.handle) }
    }
}
