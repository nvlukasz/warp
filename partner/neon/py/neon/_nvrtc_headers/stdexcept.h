#pragma once
namespace std {
struct runtime_error {
explicit runtime_error( const std::string& what_arg );explicit runtime_error( const char* what_arg );virtual const char* what() const;
};
}  // namespace std
