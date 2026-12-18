#pragma once
#include <cstdlib>
struct NativeConfig {
    fs::path root, model;
    J config;
    NativeConfig(const fs::path& file,const fs::path& component):root(fs::absolute(component)),config(jsonFile(file)) {
        const char* override=std::getenv("COSYVOICE_MODEL_DIR");
        // component is <bundle>/cosyvoice, never the bundle/repository root.
        std::string configured=override?override:config.value("model_dir",std::string());
        model=configured.empty()?root.parent_path()/"models/cosyvoice":fs::path(configured);
        if(model.is_relative())model=fs::absolute(file).parent_path()/model;
    }
    fs::path file(const std::string& key) const {
        fs::path value=config.at("files").at(key).get<std::string>();
        return value.is_absolute()?value:model/value;
    }
    fs::path plugin() const {
        fs::path value=config.at("plugin").get<std::string>();
        return value.is_absolute()?value:root/value;
    }
};
