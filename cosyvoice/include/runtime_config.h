#pragma once
#include <cstdlib>
struct NativeConfig {
    fs::path root, model;
    J config;
    NativeConfig(const fs::path& file,const fs::path& repo):root(fs::absolute(repo)),config(jsonFile(file)) {
        const char* override=std::getenv("COSYVOICE_MODEL_DIR");
        model=override?fs::path(override):fs::path(config.at("model_dir").get<std::string>());
        if(model.is_relative())model=fs::absolute(file).parent_path()/model;
    }
    fs::path file(const std::string& key) const {
        fs::path value=config.at("files").at(key).get<std::string>();
        return value.is_absolute()?value:model/value;
    }
    fs::path plugin() const {
        const char* override=std::getenv("EDGELLM_PLUGIN_PATH");
        fs::path value=override?std::string(override):config.at("plugin").get<std::string>();
        return value.is_absolute()?value:root/value;
    }
};
