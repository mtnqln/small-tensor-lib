#include <fcntl.h>
#include <small-cuda-lib/mapped_file.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace smallcudalib {

MappedFile::MappedFile(const std::string& path):
    data_ptr{nullptr},path{path},len{},fd{} {
        char* addr = read_data(path);
};

MappedFile::~MappedFile(){
    if (data_ptr) munmap(const_cast<char*>(data_ptr), len);
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_ptr{std::exchange(other.data_ptr, nullptr)},
        len{std::exchange(other.len, 0)} {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        if (data_ptr) munmap(const_cast<char*>(data_ptr), len);
        data_ptr = std::exchange(other.data_ptr, nullptr);
        len = std::exchange(other.len, 0);
    }
    return *this;
}

char* MappedFile::get_ptr(){
    return this->data_ptr;
};

size_t MappedFile::get_size(){
    return this->len;
};

char* MappedFile::read_data(const std::string& path){
    struct stat sb;

    fd = open(path.c_str(), O_RDONLY);
    if (fd == -1){
        throw std::system_error(errno,std::generic_category(),"open() failed");
    }

    if (fstat(fd, &sb) == -1){  // To obtain file size
        close(fd);
        throw std::system_error(errno,std::generic_category(),"Obtaining file size failed");
    } else {
        len = sb.st_size;
    }

    void* ptr = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);

    if (ptr == MAP_FAILED){
        close(fd);
        throw std::system_error(errno,std::generic_category(),"mmap failed");
    };
    close(fd);

    data_ptr = static_cast<char*>(ptr);
    return data_ptr;
};
}
