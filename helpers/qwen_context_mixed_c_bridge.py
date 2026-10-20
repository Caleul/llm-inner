"""Generate a test-only C ABI bridge, entered after the model's runtime starts."""


def source(bindings):
    assignments=[]
    for n,values in sorted(bindings.items()):
        assignments.append(f'if(n=={n}u){{joint=(joint_fn)(uintptr_t)({values["joint"]}ull+slide);entries=(entry_fn*)(uintptr_t)({values["entries"]}ull+slide);}}')
    return r'''
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <mach-o/dyld.h>
#include <time.h>
typedef float(*joint_fn)(const float*,size_t,size_t,float*);
typedef float(*entry_fn)(const float*,size_t);
static ssize_t original_read(int fd,void*buffer,size_t count){return syscall(SYS_read,fd,buffer,count);}
static int entered;
static uint32_t word(const unsigned char*raw,size_t*at){uint32_t value;memcpy(&value,raw+*at,4);*at+=4;return value;}
static void send_all(const void*data,size_t size){const unsigned char*p=data;while(size){ssize_t n=write(1,p,size);if(n<=0)_exit(4);p+=n;size-=n;}}
static void work(void){size_t size=0,capacity=65536;unsigned char*raw=malloc(capacity);for(;;){if(size==capacity){capacity*=2;raw=realloc(raw,capacity);}ssize_t n=original_read(0,raw+size,capacity-size);if(n<0)_exit(5);if(!n)break;size+=n;}
 intptr_t slide=0;int found=0;for(uint32_t image=0;image<_dyld_image_count();image++){if(_dyld_get_image_header(image)->filetype==MH_EXECUTE){if(found)_exit(9);slide=_dyld_get_image_vmaddr_slide(image);found=1;}}if(!found)_exit(10);size_t at=0;
 while(at<size){if(size-at<12)_exit(6);uint32_t kind=word(raw,&at),count=word(raw,&at),row=word(raw,&at);if(kind>1||size-at<(size_t)count*4)_exit(7);const float*input=(const float*)(raw+at);at+=(size_t)count*4;uint32_t n=count/5120u;uint32_t status=0,length=kind?1u:248320u;joint_fn joint=0;entry_fn*entries=0;
 BINDINGS
 if(!count||count%5120u){status=1;length=0;}else if(kind&&row>=248320u){status=1;length=2;}else if(!joint){status=1;length=1;}
 uint32_t header[2]={status,length};if(status){send_all(header,8);continue;}float*output=malloc((size_t)length*4);struct timespec start,end;clock_gettime(CLOCK_MONOTONIC_RAW,&start);if(kind)output[0]=entries[row](input,count);else joint(input,count,248320u,output);clock_gettime(CLOCK_MONOTONIC_RAW,&end);double seconds=(end.tv_sec-start.tv_sec)+(end.tv_nsec-start.tv_nsec)*1e-9;fprintf(stderr,"{\"kind\":%u,\"coordinates\":%u,\"forwardSeconds\":%.9f}\n",kind,count,seconds);send_all(header,8);send_all(output,(size_t)length*4);free(output);}
 free(raw);_exit(0);}
static ssize_t test_read(int fd,void*buffer,size_t count){if(fd==0&&!entered){entered=1;work();}return original_read(fd,buffer,count);}
__attribute__((used))static struct{const void*replacement;const void*original;} interpose __attribute__((section("__DATA,__interpose")))={(const void*)&test_read,(const void*)&read};
'''.replace('BINDINGS',''.join(assignments))
