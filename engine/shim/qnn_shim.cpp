// Thin C bridge over the Qualcomm QNN C API: load a context binary on the HTP
// (NPU) backend and execute its single graph with caller-owned buffers.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

namespace {
QNN_INTERFACE_VER_TYPE g_qnn;
QNN_SYSTEM_INTERFACE_VER_TYPE g_sys;
Qnn_BackendHandle_t g_backend = nullptr;
Qnn_DeviceHandle_t g_device = nullptr;
bool g_ready = false;

struct Io {
  std::string name;
  std::vector<uint32_t> dims;
  Qnn_Tensor_t tensor;
  uint64_t bytes;
};
struct Model {
  Qnn_ContextHandle_t ctx = nullptr;
  Qnn_GraphHandle_t graph = nullptr;
  std::vector<Io> in, out;
  std::vector<Qnn_Tensor_t> tin, tout;
};

uint64_t elem_bytes(Qnn_DataType_t t) {
  uint32_t lo = static_cast<uint32_t>(t) & 0xff;  // BCD bit width, e.g. 0x16 = 16 bits
  return ((lo >> 4) * 10 + (lo & 15)) / 8;
}

void copy_ios(const Qnn_Tensor_t* src, uint32_t n, std::vector<Io>& dst) {
  dst.resize(n);
  for (uint32_t i = 0; i < n; i++) {
    Io& io = dst[i];
    io.tensor = src[i];  // v1 and v2 share this prefix
    io.name = src[i].v1.name ? src[i].v1.name : "";
    io.dims.assign(src[i].v1.dimensions, src[i].v1.dimensions + src[i].v1.rank);
    io.bytes = elem_bytes(src[i].v1.dataType);
    for (uint32_t d : io.dims) io.bytes *= d;
  }
}

void finish_ios(std::vector<Io>& ios, std::vector<Qnn_Tensor_t>& ts) {
  ts.resize(ios.size());
  for (size_t i = 0; i < ios.size(); i++) {
    Io& io = ios[i];
    io.tensor.v1.name = io.name.c_str();
    io.tensor.v1.dimensions = io.dims.data();
    io.tensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    io.tensor.v1.clientBuf.data = nullptr;
    io.tensor.v1.clientBuf.dataSize = static_cast<uint32_t>(io.bytes);
    ts[i] = io.tensor;
  }
}

int set_burst() {
  QnnDevice_Infrastructure_t infra = nullptr;
  if (!g_qnn.deviceGetInfrastructure || g_qnn.deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return -1;
  auto* htp = static_cast<QnnHtpDevice_Infrastructure_t*>(infra);
  if (htp->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return -2;
  uint32_t id = 0;
  if (htp->perfInfra.createPowerConfigId(0, 0, &id) != QNN_SUCCESS) return -3;
  QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
  dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  auto& d = dcvs.dcvsV3Config;
  d.contextId = id;
  d.setDcvsEnable = 1; d.dcvsEnable = 0;
  d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
  d.setSleepLatency = 1; d.sleepLatency = 40;
  d.setSleepDisable = 0; d.sleepDisable = 0;
  d.setBusParams = 1;
  d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  d.setCoreParams = 1;
  d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
  QnnHtpPerfInfrastructure_PowerConfig_t rpc = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
  rpc.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
  rpc.rpcControlLatencyConfig = 100;
  const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, &rpc, nullptr};
  return htp->perfInfra.setPowerConfig(id, cfgs) == QNN_SUCCESS ? 0 : -4;
}
}  // namespace

extern "C" {

// Returns 0 on success. burst: 1 = request the high-performance power mode.
// *burst_status receives 0 if burst was applied, negative otherwise.
int qs_init(const char* backend_lib, const char* system_lib, int burst, int* burst_status) {
  if (g_ready) return 0;
  void* b = dlopen(backend_lib, RTLD_NOW | RTLD_GLOBAL);
  if (!b) { fprintf(stderr, "qs_init: %s\n", dlerror()); return 1; }
  void* s = dlopen(system_lib, RTLD_NOW | RTLD_GLOBAL);
  if (!s) { fprintf(stderr, "qs_init: %s\n", dlerror()); return 2; }
  typedef Qnn_ErrorHandle_t (*GetQ)(const QnnInterface_t***, uint32_t*);
  typedef Qnn_ErrorHandle_t (*GetS)(const QnnSystemInterface_t***, uint32_t*);
  auto getq = reinterpret_cast<GetQ>(dlsym(b, "QnnInterface_getProviders"));
  auto gets = reinterpret_cast<GetS>(dlsym(s, "QnnSystemInterface_getProviders"));
  if (!getq || !gets) return 3;
  const QnnInterface_t** qp = nullptr; uint32_t nq = 0;
  const QnnSystemInterface_t** sp = nullptr; uint32_t ns = 0;
  if (getq(&qp, &nq) != QNN_SUCCESS || nq == 0) return 4;
  if (gets(&sp, &ns) != QNN_SUCCESS || ns == 0) return 5;
  g_qnn = qp[0]->QNN_INTERFACE_VER_NAME;
  g_sys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
  if (g_qnn.backendCreate(nullptr, nullptr, &g_backend) != QNN_SUCCESS) return 6;
  if (g_qnn.deviceCreate) {
    Qnn_ErrorHandle_t e = g_qnn.deviceCreate(nullptr, nullptr, &g_device);
    if (e != QNN_SUCCESS && e != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) return 7;
  }
  int bs = burst ? set_burst() : 1;
  if (burst_status) *burst_status = bs;
  g_ready = true;
  return 0;
}

void* qs_load(const char* path) {
  if (!g_ready) return nullptr;
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); return nullptr; }
  fseek(f, 0, SEEK_END); long size = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  size_t got = fread(buf.data(), 1, buf.size(), f); fclose(f);
  if (got != buf.size()) return nullptr;

  auto* m = new Model();
  std::string graph_name;
  QnnSystemContext_Handle_t sys = nullptr;
  if (g_sys.systemContextCreate(&sys) != QNN_SUCCESS) { delete m; return nullptr; }
  const QnnSystemContext_BinaryInfo_t* info = nullptr; Qnn_ContextBinarySize_t isz = 0;
  bool ok = g_sys.systemContextGetBinaryInfo(sys, buf.data(), buf.size(), &info, &isz) == QNN_SUCCESS && info;
  if (ok) {
    const QnnSystemContext_GraphInfo_t* graphs = nullptr; uint32_t n = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { graphs = info->contextBinaryInfoV1.graphs; n = info->contextBinaryInfoV1.numGraphs; }
    else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { graphs = info->contextBinaryInfoV2.graphs; n = info->contextBinaryInfoV2.numGraphs; }
    else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) { graphs = info->contextBinaryInfoV3.graphs; n = info->contextBinaryInfoV3.numGraphs; }
    ok = graphs && n >= 1;
    if (ok) {
      // graphInfoV1 is a prefix of V2 and V3
      const QnnSystemContext_GraphInfoV1_t& g = graphs[0].graphInfoV1;
      graph_name = g.graphName;
      copy_ios(g.graphInputs, g.numGraphInputs, m->in);
      copy_ios(g.graphOutputs, g.numGraphOutputs, m->out);
    }
  }
  g_sys.systemContextFree(sys);
  if (!ok) { fprintf(stderr, "qs_load: cannot read binary info of %s\n", path); delete m; return nullptr; }
  finish_ios(m->in, m->tin);
  finish_ios(m->out, m->tout);
  if (g_qnn.contextCreateFromBinary(g_backend, g_device, nullptr, buf.data(), buf.size(), &m->ctx, nullptr) != QNN_SUCCESS) {
    fprintf(stderr, "qs_load: contextCreateFromBinary failed for %s\n", path); delete m; return nullptr;
  }
  if (g_qnn.graphRetrieve(m->ctx, graph_name.c_str(), &m->graph) != QNN_SUCCESS) {
    fprintf(stderr, "qs_load: graphRetrieve(%s) failed\n", graph_name.c_str()); delete m; return nullptr;
  }
  return m;
}

int qs_count(void* h, int output) { auto* m = static_cast<Model*>(h); return static_cast<int>(output ? m->out.size() : m->in.size()); }
const char* qs_name(void* h, int output, int i) { auto* m = static_cast<Model*>(h); return (output ? m->out : m->in)[i].name.c_str(); }
uint64_t qs_bytes(void* h, int output, int i) { auto* m = static_cast<Model*>(h); return (output ? m->out : m->in)[i].bytes; }
uint32_t qs_dtype(void* h, int output, int i) { auto* m = static_cast<Model*>(h); return static_cast<uint32_t>((output ? m->out : m->in)[i].tensor.v1.dataType); }

// in/out: arrays of buffer pointers in tensor order; each buffer is qs_bytes() long.
int qs_execute(void* h, void** in, void** out) {
  auto* m = static_cast<Model*>(h);
  for (size_t i = 0; i < m->tin.size(); i++) m->tin[i].v1.clientBuf.data = in[i];
  for (size_t i = 0; i < m->tout.size(); i++) m->tout[i].v1.clientBuf.data = out[i];
  Qnn_ErrorHandle_t e = g_qnn.graphExecute(m->graph, m->tin.data(), static_cast<uint32_t>(m->tin.size()),
                                           m->tout.data(), static_cast<uint32_t>(m->tout.size()), nullptr, nullptr);
  return e == QNN_SUCCESS ? 0 : static_cast<int>(e & 0x7fffffff);
}

void qs_free(void* h) {
  auto* m = static_cast<Model*>(h);
  if (m->ctx) g_qnn.contextFree(m->ctx, nullptr);
  delete m;
}
}
