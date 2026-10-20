// Reference-only full-model execution. This is never the final model artifact.
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>

int main(int argc,char **argv){
    if(argc!=3)return 2;
    int n=std::atoi(argv[2]);if(n<1 || n>=262144)return 3;
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file(argv[1],mp);if(!model)return 4;
    int h=llama_model_n_embd(model);
    auto cp=llama_context_default_params();
    cp.n_ctx=n<256?256:n;cp.n_batch=n;cp.n_ubatch=n;
    cp.n_threads=1;cp.n_threads_batch=1;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;
    auto ctx=llama_init_from_model(model,cp);if(!ctx)return 5;
    auto batch=llama_batch_init(n,h,1);batch.n_tokens=n;
    size_t count=static_cast<size_t>(n)*h;
    if(std::fread(batch.embd,sizeof(float),count,stdin)!=count)return 6;
    if(std::fgetc(stdin)!=EOF)return 7;
    for(int i=0;i<n;i++){
        batch.pos[i]=i;batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=(i==n-1);
    }
    auto begin=std::chrono::steady_clock::now();
    int status=llama_decode(ctx,batch);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    if(status)return 8;
    auto logits=llama_get_logits_ith(ctx,-1);if(!logits)return 9;
    int v=llama_vocab_n_tokens(llama_model_get_vocab(model));
    if(std::fwrite(logits,sizeof(float),v,stdout)!=static_cast<size_t>(v))return 10;
    std::fprintf(stderr,"QWEN_CPU_REFERENCE|positions=%d|hidden=%d|logits=%d|forwardSeconds=%.9f\n",n,h,v,seconds);
    llama_batch_free(batch);llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
}
