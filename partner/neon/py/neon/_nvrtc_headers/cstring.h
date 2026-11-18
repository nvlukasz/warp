#pragma once

namespace __jitify_cstring_ns {
char* strcpy ( char * destination, const char * source );
int strcmp ( const char * str1, const char * str2 );
char* strerror( int errnum );
} // namespace __jitify_cstring_ns
namespace std { using namespace __jitify_cstring_ns; }
using namespace __jitify_cstring_ns;
