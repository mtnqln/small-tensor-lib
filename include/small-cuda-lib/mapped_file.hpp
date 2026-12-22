#pragma once
#include <string>

namespace smallcudalib {

class MappedFile{
    public:
        explicit MappedFile(const std::string& path);
        ~MappedFile();
        //copy
        MappedFile(const MappedFile&) = delete;             // no copy construction
        MappedFile& operator=(const MappedFile&) = delete;  // no copy initialization
        //move
        MappedFile(MappedFile&& other) noexcept;
        MappedFile& operator=(MappedFile&& other) noexcept;

        char* get_ptr();
        size_t get_size();
    private:
        std::string path;
        char* data_ptr;
        size_t len;
        int fd;
        char* read_data(const std::string& path);
};

}
