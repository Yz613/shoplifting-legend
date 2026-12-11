import React, { useRef, useState, useEffect } from 'react';
import { StyleSheet, SafeAreaView, StatusBar, Platform, BackHandler, Text, View } from 'react-native';
import { WebView } from 'react-native-webview';
import {
  PUBLIC_URL,
  isAllowedWebViewUrl,
  rewriteLocalhostOAuthRedirect,
} from './webviewSecurity';

export default function App() {
  const webViewRef = useRef(null);

  // Connect to the public Render URL
  const [currentUrl, setCurrentUrl] = useState(PUBLIC_URL);
  const [key, setKey] = useState(1);

  // Handle Android physical back button
  useEffect(() => {
    const onBackPress = () => {
      if (webViewRef.current) {
        webViewRef.current.goBack();
        return true;
      }
      return false;
    };
    BackHandler.addEventListener('hardwareBackPress', onBackPress);
    return () => BackHandler.removeEventListener('hardwareBackPress', onBackPress);
  }, []);

  const onShouldStartLoadWithRequest = (request) => {
    const url = request?.url;
    // Intercept Google's redirect back to localhost and rewrite to the public HTTPS backend
    const rewrittenUrl = rewriteLocalhostOAuthRedirect(url, PUBLIC_URL);
    if (rewrittenUrl) {
      setCurrentUrl(rewrittenUrl);
      setKey(prev => prev + 1);
      return false;
    }
    return isAllowedWebViewUrl(url);
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#0a0c10" />
      <WebView
        key={key}
        ref={webViewRef}
        source={{ uri: currentUrl }}
        onShouldStartLoadWithRequest={onShouldStartLoadWithRequest}
        style={styles.webview}
        originWhitelist={['https://*']}
        allowsInlineMediaPlayback={true}
        bounces={false}
        javaScriptEnabled={true}
        domStorageEnabled={true}
        sharedCookiesEnabled={true}
        thirdPartyCookiesEnabled={false}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0a0c10',
    paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight : 0,
  },
  webview: {
    flex: 1,
    backgroundColor: '#0a0c10',
  }
});
