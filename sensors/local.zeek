redef LogAscii::use_json = T;
redef SSL::ssl_ports += { 8443/tcp, 18443/tcp };
redef SSH::ports += { 2222/tcp };

event zeek_init() &priority=-100
    {
    local fields: table[Log::ID] of set[string] = {
        [Conn::LOG] = set("ts", "uid", "id.orig_h", "id.resp_h",
                          "id.resp_p", "proto", "duration", "orig_bytes",
                          "resp_bytes", "orig_pkts", "resp_pkts", "conn_state", "history"),
        [SSL::LOG] = set("ts", "uid", "version", "cipher", "curve", "established",
                         "resumed", "cert_chain_fps"),
        [SSH::LOG] = set("ts", "uid", "version", "kex_alg",
                         "cipher_alg", "mac_alg", "host_key_alg"),
        [X509::LOG] = set("ts", "fingerprint", "certificate.key_type",
                          "certificate.key_length", "certificate.not_valid_before",
                          "certificate.not_valid_after")
    };

    local disabled: set[Log::ID] = set();
    for ( id in Log::active_streams )
        if ( id !in fields )
            add disabled[id];

    for ( id in disabled )
        Log::disable_stream(id);

    for ( id in fields )
        {
        Log::remove_default_filter(id);
        Log::add_filter(id, [$name="lab_metadata", $include=fields[id]]);
        }
    }
