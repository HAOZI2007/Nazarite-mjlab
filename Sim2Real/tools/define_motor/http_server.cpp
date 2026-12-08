#include "http_server.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace nazarite::tools::motor_calibration {
namespace {
constexpr std::size_t kMaxRequest = 128 * 1024;

struct Request {
  std::string method;
  std::string target;
  std::string body;
};

std::string decode_url(const std::string& value) {
  std::string result;
  result.reserve(value.size());
  for (std::size_t i = 0; i < value.size(); ++i) {
    if (value[i] == '+') {
      result.push_back(' ');
    } else if (value[i] == '%' && i + 2 < value.size()) {
      const auto hex = value.substr(i + 1, 2);
      char* end = nullptr;
      const auto parsed = std::strtoul(hex.c_str(), &end, 16);
      if (end == hex.c_str() || *end != '\0') throw std::invalid_argument("bad URL encoding");
      result.push_back(static_cast<char>(parsed));
      i += 2;
    } else {
      result.push_back(value[i]);
    }
  }
  return result;
}

bool has_suffix(const std::string& value, const char* suffix) {
  const std::string suffix_string = suffix;
  return value.size() >= suffix_string.size() &&
         value.compare(value.size() - suffix_string.size(), suffix_string.size(),
                       suffix_string) == 0;
}

double parse_finite_number(const std::string& text) {
  std::size_t used = 0;
  const double value = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument("invalid finite number");
  }
  return value;
}

std::size_t parse_motor_id(const std::string& text) {
  std::size_t used = 0;
  const auto value = std::stoul(text, &used);
  if (used != text.size() || value >= motor::kMotorCount) {
    throw std::invalid_argument("motor ID outside 0-11");
  }
  return static_cast<std::size_t>(value);
}

std::vector<std::pair<std::string, std::string>> form_fields(const std::string& body) {
  std::vector<std::pair<std::string, std::string>> fields;
  std::size_t start = 0;
  while (start <= body.size()) {
    const auto end = body.find('&', start);
    const auto part = body.substr(start, end == std::string::npos ? end : end - start);
    const auto split = part.find('=');
    fields.emplace_back(decode_url(part.substr(0, split)),
                        split == std::string::npos ? "" : decode_url(part.substr(split + 1)));
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return fields;
}

void send_all(int fd, const std::string& data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const auto result = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (result > 0) {
      sent += static_cast<std::size_t>(result);
    } else if (result < 0 && errno == EINTR) {
      continue;
    } else {
      return;
    }
  }
}

void respond(int fd, int status, const std::string& type, const std::string& body,
             const std::string& extra = "") {
  const char* reason = status == 200 ? "OK" : status == 400 ? "Bad Request" :
                       status == 404 ? "Not Found" : status == 409 ? "Conflict" :
                       status == 405 ? "Method Not Allowed" : "Internal Server Error";
  std::ostringstream header;
  header << "HTTP/1.1 " << status << ' ' << reason << "\r\n"
         << "Content-Type: " << type << "\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Cache-Control: no-store\r\n"
         << "Connection: close\r\n" << extra << "\r\n";
  send_all(fd, header.str());
  send_all(fd, body);
}

Request read_request(int fd) {
  std::string data;
  std::array<char, 4096> buffer{};
  std::size_t header_end = std::string::npos;
  while ((header_end = data.find("\r\n\r\n")) == std::string::npos) {
    const auto count = ::recv(fd, buffer.data(), buffer.size(), 0);
    if (count <= 0) throw std::runtime_error("client disconnected");
    data.append(buffer.data(), static_cast<std::size_t>(count));
    if (data.size() > kMaxRequest) throw std::invalid_argument("request too large");
  }
  const auto first_line_end = data.find("\r\n");
  if (first_line_end == std::string::npos) throw std::invalid_argument("bad HTTP request");
  std::istringstream first(data.substr(0, first_line_end));
  Request request;
  std::string version;
  first >> request.method >> request.target >> version;
  if (request.method.empty() || request.target.empty()) throw std::invalid_argument("bad HTTP request");
  const auto headers = data.substr(first_line_end + 2, header_end - first_line_end - 2);
  std::size_t content_length = 0;
  std::istringstream lines(headers);
  std::string line;
  while (std::getline(lines, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string prefix = "Content-Length:";
    if (line.rfind(prefix, 0) == 0) content_length = std::stoul(line.substr(prefix.size()));
  }
  const auto body_start = header_end + 4;
  while (data.size() - body_start < content_length) {
    const auto count = ::recv(fd, buffer.data(), buffer.size(), 0);
    if (count <= 0) throw std::runtime_error("client disconnected during body");
    data.append(buffer.data(), static_cast<std::size_t>(count));
    if (data.size() > kMaxRequest) throw std::invalid_argument("request too large");
  }
  request.body = data.substr(body_start, content_length);
  return request;
}

std::string json_state(const MotorCalibrationService& service) {
  const auto state = service.snapshot();
  std::ostringstream json;
  json << "{\"mock\":" << (service.mock_mode() ? "true" : "false")
       << ",\"motors\":[" << std::fixed << std::setprecision(6);
  for (std::size_t id = 0; id < state.size(); ++id) {
    if (id) json << ',';
    const auto& motor = state[id];
    json << "{\"id\":" << id << ",\"has_feedback\":"
         << (motor.has_feedback ? "true" : "false")
         << ",\"angle_rad\":" << motor.angle_rad
         << ",\"angle_deg\":" << motor.angle_rad * 180.0 / 3.14159265358979323846
         << ",\"live_angle_rad\":" << motor.live_angle_rad
         << ",\"speed_rad_s\":" << motor.speed_rad_s
         << ",\"torque_nm\":" << motor.torque_nm
         << ",\"warning\":" << (motor.warning ? "true" : "false")
         << ",\"error\":" << (motor.error ? "true" : "false")
         << ",\"stale\":" << (motor.stale ? "true" : "false")
         << ",\"frozen\":" << (motor.frozen ? "true" : "false") << '}';
  }
  json << "]}";
  return json.str();
}

}  // namespace

HttpServer::HttpServer(MotorCalibrationService& service, std::string web_root, int port,
                       volatile std::sig_atomic_t* stop_flag)
    : service_(service), web_root_(std::move(web_root)), port_(port), stop_flag_(stop_flag) {}

void HttpServer::handle_client(int client_fd) {
  try {
    const auto request = read_request(client_fd);
    const auto query = request.target.find('?');
    const auto path = request.target.substr(0, query);
    if (path == "/api/state" && request.method == "GET") {
      respond(client_fd, 200, "application/json; charset=utf-8", json_state(service_));
    } else if (path == "/api/freeze" && request.method == "POST") {
      std::optional<std::size_t> id;
      std::optional<bool> frozen;
      for (const auto& [key, value] : form_fields(request.body)) {
        if (key == "id") id = parse_motor_id(value);
        else if (key == "frozen" && (value == "1" || value == "0")) {
          frozen = value == "1";
        }
      }
      if (!id || !frozen) throw std::invalid_argument("freeze request needs id and frozen=0/1");
      service_.set_frozen(*id, *frozen);
      respond(client_fd, 200, "application/json; charset=utf-8", json_state(service_));
    } else if (path == "/api/generate" && request.method == "POST") {
      XmlAngles xml_angles{};
      MotorDirections directions{};
      std::string unit = "rad";
      const auto fields = form_fields(request.body);
      for (const auto& [key, value] : fields) {
        if (key == "unit") unit = value;
      }
      if (unit != "rad" && unit != "deg") throw std::invalid_argument("unit must be rad or deg");
      for (const auto& [key, value] : fields) {
        if (key.rfind("sign_", 0) == 0) {
          const auto id = parse_motor_id(key.substr(5));
          if (value.empty() || value == "null") continue;
          if (value != "1" && value != "-1" && value != "+1") {
            throw std::invalid_argument("direction must be +1 or -1");
          }
          directions[id] = value == "-1" ? -1 : 1;
          continue;
        }
        if (key.rfind("xml_", 0) != 0) continue;
        const auto id = parse_motor_id(key.substr(4));
        if (value.empty() || value == "null") continue;
        const double number = parse_finite_number(value);
        xml_angles[id] = unit == "deg" ? number * 3.14159265358979323846 / 180.0 : number;
      }
      const auto generated = service_.generate(xml_angles, directions);
      respond(client_fd, 200, "text/plain; charset=utf-8", generated.content,
              "Content-Disposition: attachment; filename=\"" + generated.filename + "\"\r\n");
    } else if (path == "/api/state") {
      respond(client_fd, 405, "text/plain; charset=utf-8", "method not allowed\n");
    } else if (request.method != "GET") {
      respond(client_fd, 405, "text/plain; charset=utf-8", "method not allowed\n");
    } else {
      std::string filename = path == "/" ? "index.html" : path.substr(1);
      if (filename.find('/') != std::string::npos || filename.find("..") != std::string::npos) {
        respond(client_fd, 404, "text/plain; charset=utf-8", "not found\n");
      } else {
        std::ifstream file(std::filesystem::path(web_root_) / filename, std::ios::binary);
        if (!file) {
          respond(client_fd, 404, "text/plain; charset=utf-8", "not found\n");
        } else {
          std::ostringstream content;
          content << file.rdbuf();
          const auto type = has_suffix(filename, ".js") ? "text/javascript; charset=utf-8" :
                            has_suffix(filename, ".css") ? "text/css; charset=utf-8" :
                            "text/html; charset=utf-8";
          respond(client_fd, 200, type, content.str());
        }
      }
    }
  } catch (const std::exception& error) {
    respond(client_fd, 400, "text/plain; charset=utf-8", std::string("request failed: ") + error.what() + "\n");
  }
  ::close(client_fd);
}

int HttpServer::run() {
  if (port_ < 1 || port_ > 65535) throw std::invalid_argument("web port outside 1-65535");
  const int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd < 0) throw std::runtime_error("cannot create web socket");
  int reuse = 1;
  ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = htons(static_cast<std::uint16_t>(port_));
  if (::bind(server_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
      ::listen(server_fd, 8) != 0) {
    ::close(server_fd);
    throw std::runtime_error(std::string("cannot bind web server: ") + std::strerror(errno));
  }
  std::cout << "motor calibration web server: http://127.0.0.1:" << port_ << '\n';
  pollfd watcher{server_fd, POLLIN, 0};
  while (!stop_flag_ || !*stop_flag_) {
    const int ready = ::poll(&watcher, 1, 250);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0) break;
    if (ready == 0) continue;
    const int client = ::accept(server_fd, nullptr, nullptr);
    if (client >= 0) handle_client(client);
  }
  ::close(server_fd);
  return 0;
}

}  // namespace nazarite::tools::motor_calibration
