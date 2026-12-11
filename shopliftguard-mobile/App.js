import React, { useRef, useState, useEffect } from 'react';
import { StyleSheet, SafeAreaView, StatusBar, Platform, BackHandler, Text, View } from 'react-native';
import { WebView } from 'react-native-webview';

const TRUSTED_ORIGINS = [
  'https://shopliftguard-backend.onrender.com',
  'https://accounts.google.com',
  'https://*.google.com',
];

export default function App() {
  const webViewRef = useRef(null);

  // Connect to the public Render URL
  const publicUrl = 'https://shopliftguard-backend.onrender.com';
  const [currentUrl, setCurrentUrl] = useState(publicUrl);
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
    // Intercept Google's redirect back to localhost
    // We rewrite the URL to use our public localtunnel URL and force the WebView to load it
    if (request.url.startsWith('http://localhost:8000/auth')) {
      const newUrl = request.url.replace('http://localhost:8000', publicUrl);
      setCurrentUrl(newUrl);
      setKey(prev => prev + 1);
      return false;
    }
    return true;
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
        originWhitelist={TRUSTED_ORIGINS}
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
